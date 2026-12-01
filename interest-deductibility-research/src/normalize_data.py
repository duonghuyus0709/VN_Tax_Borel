"""Phase 6a: raw responses -> long table -> canonical wide tables.

Outputs (data/processed/):
  fs_long_<freq>_<type>.parquet     every numeric provider value + provenance
  annual_financial_separate.parquet, annual_financial_consolidated.parquet,
  quarterly_financial_separate.parquet, quarterly_financial_consolidated.parquet
  value_status_<freq>_<type>.parquet  per (firm-period, variable) missing taxonomy
  data/metadata/quarterly_basis.json  empirical YTD-vs-standalone test

Only mapping rows with status=confirmed are used, unless --allow-proposed is
passed (pilot only; output then carries mapping_status='proposed').

Missing-value taxonomy (value_status):
  observed           numeric value returned
  null_in_row        provider row exists, field present, value null
  field_absent       provider row exists, mapped field not in it
  row_absent         no provider row for the firm-period (call succeeded)
  permission_denied  the covering call failed with auth/permission error
  call_failed        the covering call failed for another reason
  unmapped           canonical variable has no confirmed provider path
No status is converted to zero.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.common import METADATA, PROCESSED, RAW, get_logger, read_raw
from src.fs_parse import payload_records, to_long

log = get_logger("normalize_data")
DATASETS = ["annual_separate", "annual_consolidated", "quarterly_separate", "quarterly_consolidated"]
KEY = ["ticker", "fiscal_year", "fiscal_quarter", "statement_type"]


def load_mapping(allow_proposed: bool) -> pd.DataFrame:
    m = pd.read_csv(METADATA / "financial_item_mapping.csv", dtype=str)
    ok = ["confirmed", "proposed"] if allow_proposed else ["confirmed"]
    m = m[m["status"].isin(ok) & m["api_path"].notna()]
    if allow_proposed:  # one proposal per variable: rank 1
        m = m[(m["status"] == "confirmed") | (m["rank"] == "1")]
        m = m.sort_values("status").drop_duplicates("canonical")  # confirmed wins
    return m


def build_long(ds: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, calls = [], []
    for f in sorted((RAW / ds).glob("*.json.gz")):
        blob = read_raw(f)
        meta = blob["meta"]
        req = meta["request"]
        calls.append({"task_key": meta["task_key"], "status": meta["status"],
                      "statement": req.get("statement"), "year": req["years"][0],
                      "tickers": req["tickers"]})
        if meta["status"] != "ok":
            continue
        src = {"dataset": ds, "task_key": meta["task_key"], "req_statement": req.get("statement"),
               "req_type": req.get("type"), "req_audited": req.get("audited"),
               "received_at": meta["received_at"], "raw_sha256": meta.get("sha256")}
        df = to_long(payload_records(blob["payload"]), src)
        if len(df):
            frames.append(df)
    long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(long):
        long["ticker"] = long["ticker"].astype(str).str.upper()
        long["fiscal_year"] = pd.to_numeric(long["year"], errors="coerce").astype("Int64")
        q = pd.to_numeric(long["quarter"], errors="coerce")
        long["fiscal_quarter"] = q.where(q.between(1, 4)).astype("Int64") if ds.startswith("quarterly") \
            else pd.Series(pd.NA, index=long.index, dtype="Int64")
        long["statement_type"] = ds.split("_")[1]
        long["report_version"] = (long["audited_meta"].astype(str) + "|" +
                                  long["report_date_meta"].astype(str))
    return long, pd.DataFrame(calls)


def to_wide(long: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if long.empty or mapping.empty:
        return pd.DataFrame(), pd.DataFrame()
    pm = mapping.set_index("api_path")["canonical"].to_dict()
    sub = long[long["field_path"].isin(pm)].copy()
    sub["canonical"] = sub["field_path"].map(pm)
    # version uniqueness: more than one provider record per key+variable is logged
    vk = KEY + ["canonical"]
    nver = sub.groupby(vk, dropna=False)["report_version"].nunique()
    multi = nver[nver > 1]
    if len(multi):
        log.warning("%d firm-period-variable cells have >1 report version; "
                    "all kept in fs_long, preferred version selected", len(multi))
    # preference: audited flag truthy first, then latest report date
    sub["_aud_rank"] = sub["audited_meta"].astype(str).str.lower().isin(["true", "1", "audited", "yes"]).astype(int)
    sub = sub.sort_values(["_aud_rank", "report_date_meta"], ascending=[False, False], na_position="last")
    first = sub.drop_duplicates(vk, keep="first")
    wide = first.pivot_table(index=KEY, columns="canonical", values="value", aggfunc="first", dropna=False)
    wide = wide.reset_index()
    ver = first.groupby(KEY, dropna=False).agg(report_version=("report_version", "first"),
                                               source_task_keys=("task_key", lambda s: "|".join(sorted(set(s)))),
                                               raw_sha256=("raw_sha256", lambda s: "|".join(sorted(set(map(str, s))))))
    wide = wide.merge(ver.reset_index(), on=KEY, how="left")
    return wide, first


def value_status(long: pd.DataFrame, calls: pd.DataFrame, mapping: pd.DataFrame,
                 universe: list[str], periods: list[tuple], stype: str) -> pd.DataFrame:
    """Cartesian firm x period x canonical variable with a status label."""
    from src.common import load_yaml
    spec = load_yaml("financial_item_mapping.yaml")
    stmt_of = {}
    for sec, st in (("income_statement", "incomestatement"), ("balance_sheet", "balancesheet"),
                    ("cash_flow", "cashflow")):
        for v in spec[sec]:
            stmt_of[v] = st
    pm = mapping.set_index("canonical")["api_path"].to_dict()
    grid = pd.MultiIndex.from_product([universe, [p[0] for p in periods] if periods else [],
                                       list(stmt_of)], names=["ticker", "period_idx", "canonical"]).to_frame(index=False)
    if grid.empty:
        return grid
    per = pd.DataFrame(periods, columns=["fiscal_year", "fiscal_quarter"]).reset_index(names="period_idx")
    grid = grid.merge(per, on="period_idx").drop(columns="period_idx")
    grid["statement"] = grid["canonical"].map(stmt_of)
    grid["statement_type"] = stype
    # call status per (ticker, statement, year)
    cs = calls.explode("tickers").rename(columns={"tickers": "ticker", "year": "fiscal_year"})
    cs = cs.sort_values("status").drop_duplicates(["ticker", "statement", "fiscal_year"])
    grid = grid.merge(cs[["ticker", "statement", "fiscal_year", "status"]].rename(columns={"status": "call_status"}),
                      on=["ticker", "statement", "fiscal_year"], how="left")
    rows_present = long[KEY[:3]].drop_duplicates().assign(row_present=True) if len(long) else \
        pd.DataFrame(columns=KEY[:3] + ["row_present"])
    grid = grid.merge(rows_present, on=KEY[:3], how="left")
    lv = long.loc[long["field_path"].isin(pm.values()), KEY[:3] + ["field_path", "value", "is_null"]] if len(long) else \
        pd.DataFrame(columns=KEY[:3] + ["field_path", "value", "is_null"])
    grid["field_path"] = grid["canonical"].map(pm)
    lv = lv.groupby(KEY[:3] + ["field_path"], dropna=False).agg(value=("value", "first"),
                                                                  is_null=("is_null", "all")).reset_index()
    grid = grid.merge(lv, on=KEY[:3] + ["field_path"], how="left")
    st = np.select(
        [grid["field_path"].isna(),
         grid["call_status"].isin(["auth_error", "permission_denied"]),
         grid["call_status"].isin(["error", "not_found"]) | grid["call_status"].isna(),
         grid["row_present"].ne(True),
         grid["value"].notna(),
         grid["is_null"].eq(True)],
        ["unmapped", "permission_denied", "call_failed", "row_absent", "observed", "null_in_row"],
        default="field_absent")
    grid["value_status"] = st
    return grid[["ticker", "fiscal_year", "fiscal_quarter", "statement_type", "canonical", "value_status"]]


def quarterly_basis_test(qwide: pd.DataFrame, awide: pd.DataFrame, flows: list[str]) -> dict:
    """Compare Q4 and sum(Q1..Q4) with the annual figure, per flow variable."""
    out = {}
    if qwide.empty or awide.empty:
        return out
    for v in flows:
        if v not in qwide or v not in awide:
            continue
        q = qwide[["ticker", "fiscal_year", "fiscal_quarter", v]].dropna()
        full = q.groupby(["ticker", "fiscal_year"]).filter(lambda g: g["fiscal_quarter"].nunique() == 4)
        if full.empty:
            continue
        s = full.groupby(["ticker", "fiscal_year"])[v].sum().rename("q_sum")
        q4 = full[full["fiscal_quarter"] == 4].set_index(["ticker", "fiscal_year"])[v].rename("q4")
        a = awide.set_index(["ticker", "fiscal_year"])[v].rename("annual")
        j = pd.concat([s, q4, a], axis=1, join="inner").dropna()
        j = j[j["annual"].abs() > 0]
        if j.empty:
            continue
        tol = 0.005
        out[v] = {"n_firm_years": int(len(j)),
                  "share_sum_matches_annual": float(((j["q_sum"] / j["annual"] - 1).abs() < tol).mean()),
                  "share_q4_matches_annual": float(((j["q4"] / j["annual"] - 1).abs() < tol).mean())}
    shares_sum = [r["share_sum_matches_annual"] for r in out.values()]
    shares_q4 = [r["share_q4_matches_annual"] for r in out.values()]
    verdict = "undetermined"
    if shares_sum and np.median(shares_sum) > 0.8 and np.median(shares_q4) < 0.2:
        verdict = "standalone"
    elif shares_q4 and np.median(shares_q4) > 0.8:
        verdict = "ytd"
    return {"by_variable": out, "verdict": verdict,
            "note": "Annual statements are audited; quarterly are not, so exact matches "
                    "below 100% are expected (audit adjustments)."}


def add_standalone_quarters(q: pd.DataFrame, flows: list[str], basis: str) -> pd.DataFrame:
    """Create *_q standalone flows. Stocks are never differenced."""
    q = q.sort_values(["ticker", "statement_type", "fiscal_year", "fiscal_quarter"]).copy()
    for v in flows:
        if v not in q:
            continue
        if basis == "standalone":
            q[f"{v}_q"] = q[v]
            q[f"{v}_ytd"] = q.groupby(["ticker", "statement_type", "fiscal_year"])[v].cumsum(min_count=1)
        elif basis == "ytd":
            prev = q.groupby(["ticker", "statement_type", "fiscal_year"])[v].shift(1)
            prevq = q.groupby(["ticker", "statement_type", "fiscal_year"])["fiscal_quarter"].shift(1)
            ok = (q["fiscal_quarter"] == 1) | (prevq == q["fiscal_quarter"] - 1)
            q[f"{v}_ytd"] = q[v]
            q[f"{v}_q"] = np.where(q["fiscal_quarter"] == 1, q[v], np.where(ok, q[v] - prev, np.nan))
    q["quarterly_basis"] = basis
    return q


def main(allow_proposed: bool = False):
    from src.common import load_yaml
    spec = load_yaml("financial_item_mapping.yaml")
    flows = [v for sec in ("income_statement", "cash_flow") for v, s in spec[sec].items() if s.get("nature") == "flow"]
    mapping = load_mapping(allow_proposed)
    if mapping.empty:
        log.error("no usable mapping rows (status=confirmed). Review data/metadata/financial_item_mapping.csv "
                  "or pass --allow-proposed for a pilot run.")
    rc = load_yaml("research_config.yaml")["study"]
    wides = {}
    for ds in DATASETS:
        if not (RAW / ds).exists() or not any((RAW / ds).glob("*.json.gz")):
            log.warning("%s: no raw data", ds)
            continue
        long, calls = build_long(ds)
        if len(long):
            long.to_parquet(PROCESSED / f"fs_long_{ds}.parquet", index=False)
        wide, _ = to_wide(long, mapping)
        if len(wide):
            wide["mapping_status"] = "proposed" if allow_proposed else "confirmed"
        wides[ds] = wide
        freq, stype = ds.split("_")
        tick = sorted(set(sum(calls["tickers"].tolist(), []))) if len(calls) else []
        lo, hi = rc["annual_years" if freq == "annual" else "quarterly_years"]
        periods = [(y, pd.NA) for y in range(lo, hi + 1)] if freq == "annual" else \
            [(y, q) for y in range(lo, hi + 1) for q in (1, 2, 3, 4)]
        vs = value_status(long, calls, mapping, tick, periods, stype)
        if len(vs):
            vs.to_parquet(PROCESSED / f"value_status_{ds}.parquet", index=False)
        log.info("%s: long=%d rows, wide=%d obs", ds, len(long), len(wide))

    basis = {}
    for stype in ("separate", "consolidated"):
        qw, aw = wides.get(f"quarterly_{stype}", pd.DataFrame()), wides.get(f"annual_{stype}", pd.DataFrame())
        basis[stype] = quarterly_basis_test(qw, aw, flows)
        if len(qw):
            wides[f"quarterly_{stype}"] = add_standalone_quarters(qw, flows, basis[stype].get("verdict", "undetermined"))
    (METADATA / "quarterly_basis.json").write_text(json.dumps(basis, indent=2), encoding="utf-8")

    names = {"annual_separate": "annual_financial_separate", "annual_consolidated": "annual_financial_consolidated",
             "quarterly_separate": "quarterly_financial_separate",
             "quarterly_consolidated": "quarterly_financial_consolidated"}
    for ds, w in wides.items():
        if len(w):
            w.to_parquet(PROCESSED / f"{names[ds]}.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-proposed", action="store_true")
    main(ap.parse_args().allow_proposed)
