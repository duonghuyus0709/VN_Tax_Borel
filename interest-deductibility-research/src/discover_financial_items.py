"""Phase 2: build the provider field catalog and propose canonical mappings.

Input : every stored raw financial-statement / ratio response
        (data/raw/_discovery and data/raw/{annual,quarterly}_{separate,consolidated}).
Output: data/metadata/provider_field_catalog.parquet|csv  - every observed field path
        data/metadata/financial_item_mapping.csv           - canonical -> provider path

Mapping rows carry `status`:
  proposed   - best keyword match, NOT yet usable for research variables
  confirmed  - set by a researcher after checking label / VAS code / magnitudes
  rejected   - candidate was wrong; resolver will not re-propose it
  unavailable- no provider path exists; variable listed in unavailable_fields.csv
Human decisions (confirmed/rejected/unavailable) are never overwritten.
"""
from __future__ import annotations

import re

import pandas as pd

from src.common import METADATA, RAW, get_logger, load_yaml, read_raw
from src.fs_parse import payload_records, snake, to_long

log = get_logger("discover_financial_items")
MAP_CSV = METADATA / "financial_item_mapping.csv"
FS_DATASETS = ["_discovery", "annual_separate", "annual_consolidated",
               "quarterly_separate", "quarterly_consolidated", "financial_ratios"]
SECTION_TO_STATEMENT = {"income_statement": "incomestatement",
                        "balance_sheet": "balancesheet",
                        "cash_flow": "cashflow"}


def collect_long(datasets=FS_DATASETS, limit_files: int | None = None) -> pd.DataFrame:
    frames = []
    for ds in datasets:
        d = RAW / ds
        if not d.exists():
            continue
        files = sorted(d.glob("*.json.gz"))[:limit_files]
        for f in files:
            blob = read_raw(f)
            meta = blob["meta"]
            req = meta.get("request", {})
            if meta.get("status") != "ok" or req.get("fn") not in ("get_financial_statement", "get_ratios"):
                continue
            src = {"dataset": ds, "task_key": meta["task_key"], "endpoint": req.get("fn"),
                   "req_statement": req.get("statement", "ratio"), "req_type": req.get("type"),
                   "req_audited": req.get("audited"),
                   "req_frequency": "quarterly" if req.get("quarters") else "annual"}
            df = to_long(payload_records(blob["payload"]), src)
            if len(df):
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_catalog(long: pd.DataFrame) -> pd.DataFrame:
    if long.empty:
        return long
    g = long.groupby(["endpoint", "req_statement", "field_path"], dropna=False)
    cat = g.agg(n_obs=("value", "size"),
                n_numeric=("value", "count"),
                n_null=("is_null", "sum"),
                n_negative=("value", lambda s: int((s < 0).sum())),
                n_zero=("value", lambda s: int((s == 0).sum())),
                median_abs=("value", lambda s: float(s.abs().median()) if s.notna().any() else None),
                n_tickers=("ticker", "nunique"),
                types_seen=("req_type", lambda s: ",".join(sorted(map(str, set(s)))))
                ).reset_index()
    cat["path_snake"] = cat["field_path"].map(snake)
    return cat.sort_values(["endpoint", "req_statement", "field_path"])


def _tokens_match(path: str, spec: dict) -> float | None:
    p = snake(path)
    leaf = p.split(".")[-1]
    if any(t in p for t in spec.get("exclude", [])):
        return None
    if not all(t in p for t in spec.get("include", [])):
        return None
    anyof = spec.get("any_of")
    if anyof and not any(t in p for t in anyof):
        return None
    # prefer matches on the leaf and shorter (less specific) paths
    score = sum(t in leaf for t in spec.get("include", []) + (anyof or []))
    score -= 0.01 * len(re.split(r"[._]", p))
    return score


def propose(cat: pd.DataFrame) -> pd.DataFrame:
    spec = load_yaml("financial_item_mapping.yaml")
    existing = pd.read_csv(MAP_CSV, dtype=str) if MAP_CSV.exists() else pd.DataFrame()
    keep = existing[existing["status"].isin(["confirmed", "rejected", "unavailable"])] \
        if len(existing) else existing
    rejected = set(zip(keep.get("canonical", []), keep.get("api_path", []))) if len(keep) else set()
    decided = set(keep.loc[keep["status"].isin(["confirmed", "unavailable"]), "canonical"]) if len(keep) else set()

    rows = []
    for section, items in spec.items():
        stmt = SECTION_TO_STATEMENT.get(section)
        for canon, s in items.items():
            if canon in decided:
                continue
            base = {"canonical": canon, "section": section, "nature": s.get("nature"),
                    "expected_sign": s.get("sign"), "vas_code": s.get("vas_code"),
                    "source_if_missing": s.get("source_if_missing"), "note": s.get("note")}
            if stmt is None or cat.empty:
                rows.append({**base, "api_path": None, "statement": None, "rank": None,
                             "score": None, "status": "unresolved",
                             "evidence": "no provider statement catalogued" if stmt else "manual-collection variable"})
                continue
            sub = cat[(cat["endpoint"] == "get_financial_statement") &
                      (cat["req_statement"].isin([stmt, "full"]))]
            cands = []
            for _, r in sub.iterrows():
                sc = _tokens_match(r["field_path"], s)
                if sc is not None and (canon, r["field_path"]) not in rejected:
                    cands.append((sc, r))
            cands.sort(key=lambda x: (-x[0], -x[1]["n_numeric"]))
            if not cands:
                rows.append({**base, "api_path": None, "statement": stmt, "rank": None, "score": None,
                             "status": "unresolved", "evidence": "no catalogued path matched keyword rule"})
            for rank, (sc, r) in enumerate(cands[:3], 1):
                rows.append({**base, "api_path": r["field_path"], "statement": stmt, "rank": rank,
                             "score": round(sc, 3), "status": "proposed",
                             "evidence": f"n_numeric={r['n_numeric']}, n_neg={r['n_negative']}, "
                                         f"median_abs={r['median_abs']}, tickers={r['n_tickers']}"})
    out = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True) if len(keep) else pd.DataFrame(rows)
    return out


def main():
    long = collect_long()
    cat = build_catalog(long)
    if cat.empty:
        log.warning("no successful financial-statement responses on disk; run discover_api first")
    else:
        cat.to_parquet(METADATA / "provider_field_catalog.parquet", index=False)
        cat.to_csv(METADATA / "provider_field_catalog.csv", index=False)
        log.info("catalog: %d distinct field paths", len(cat))
    m = propose(cat)
    if cat.empty:
        import json
        api = METADATA / "api_capability_report.json"
        why = "no successful provider response"
        if api.exists():
            r = json.loads(api.read_text())
            ent = r.get("authentication", {}).get("entitlement", {})
            why = (f"no API response obtainable: service period ended {ent.get('end_date')} "
                   f"(package {ent.get('list_package')}); runtime SDK lacks get_financial_statement; "
                   "ratio history limited to 2021+ for this package")
        unres = m["status"] == "unresolved"
        m.loc[unres, "status"] = "UNVERIFIED"
        m.loc[unres, "evidence"] = m.loc[unres, "evidence"].fillna("") + " | " + why
    P0 = {"interest_expense", "operating_profit", "pretax_profit", "depreciation_amortization",
          "deposit_interest_income", "lending_interest_income", "financial_income", "current_tax_expense",
          "cash_tax_paid", "capex_purchase", "total_assets", "short_term_borrowings", "long_term_borrowings",
          "cash_equivalents", "operating_cash_flow"}
    m["priority"] = m["canonical"].map(lambda c: "P0" if c in P0 else "P1")
    m.to_csv(MAP_CSV, index=False)
    log.info("mapping: %s", m["status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
