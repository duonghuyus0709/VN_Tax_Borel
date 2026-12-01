"""Extract primary statements from every downloaded PDF in document_manifest.csv.

Output: data/interim/extracted/<sha256>.parquet per document (checkpoint) and
        data/processed/extracted_financial_statements.parquet (all documents)
        data/metadata/extraction_log.csv (per document: pages found, identities, scope check)

extraction_confidence per value
  high    : value takes part in at least one passing arithmetic identity, or >= 3/4 OCR votes agree
  medium  : 2/4 votes agree and no failing identity involves the value
  low     : otherwise (1/4 agreement, or involved in a failing identity)
verification_status
  identity_verified : value enters a passing identity of its own statement
  ocr_consensus     : high agreement, no identity available
  unverified        : otherwise
"""
from __future__ import annotations

import argparse
import re

import pandas as pd
import pymupdf

from src.common import INTERIM, METADATA, PROCESSED, ROOT, get_logger, now_utc
from src.pdf_extract import (arbitrate, classify_page, extract_statement_page, identity_checks, map_codes,
                             page_header, strip)

log = get_logger("extract_documents")
OUT_DIR = INTERIM / "extracted"
UNIT_PAT = [("ty dong", 1e9), ("trieu dong", 1e6), ("nghin dong", 1e3), ("ngan dong", 1e3), ("vnd", 1.0), ("dong", 1.0)]


def detect_unit(text: str) -> tuple[str, float]:
    a = strip(text)
    m = re.search(r"don vi(?: tinh)?\s*[:.]?\s*([a-z ]{2,15})", a)
    probe = m.group(1) if m else a
    for k, mult in UNIT_PAT:
        if k in probe:
            return k, mult
    return "not_found", float("nan")


def involved_codes(results: list[dict]) -> tuple[set, set]:
    ok, bad = set(), set()
    for r in results:
        if r["status"] == "not_testable":
            continue
        lhs, rhs = r["identity"].split("=")
        codes = {lhs} | {c.lstrip("-") for c in rhs.split("+")}
        (ok if r["status"] == "pass" else bad).update(codes)
    return ok, bad


def process(doc: pd.Series) -> tuple[pd.DataFrame, dict]:
    path = ROOT / doc["local_path"]
    d = pymupdf.open(path)
    log_row = {"sha256": doc["sha256"], "ticker": doc["ticker"], "fiscal_year": doc["fiscal_year"],
               "label_statement_type": doc["statement_type"], "pages": d.page_count, "processed_at": now_utc()}
    heads = {}
    for i in range(min(d.page_count, 30)):
        h = page_header(d[i])
        heads[i] = (h, classify_page(h))
    st_all = sorted(i for i, (_, c) in heads.items() if c["kind"] in ("balancesheet", "incomestatement", "cashflow"))
    notes_start = next((i for i, (_, c) in sorted(heads.items()) if c["kind"] == "notes" and st_all and i > st_all[0]), 10 ** 6)
    # primary statements precede the notes: later pages that mention a statement name are notes
    st_pages = {k: [i for i, (_, c) in heads.items() if c["kind"] == k and i < notes_start]
                for k in ("balancesheet", "incomestatement", "cashflow")}
    scopes = {c["scope_printed"] for _, c in heads.values() if c["kind"] in st_pages and c["kind"] != "other"}
    scopes.discard("not_printed")
    printed = scopes.pop() if len(scopes) == 1 else ("conflict" if scopes else "not_printed")
    tmpl_seen = {c["template_printed"] for _, c in heads.values() if c["template_printed"]}
    fy = int(doc["fiscal_year"])
    # TT200/2014 applies to fiscal years beginning on/after 1 Jan 2015; QĐ15/2006 before.
    # The legal rule decides; the printed reference is logged for audit only.
    template = "QD15" if fy <= 2014 else "TT200"
    log_row["template_printed"] = ",".join(sorted(tmpl_seen)) if tmpl_seen else None
    unit_txt = " ".join(heads[i][0] for k in st_pages for i in st_pages[k][:1])
    unit, mult = detect_unit(unit_txt)
    log_row.update(scope_printed=printed, template=template, unit=unit,
                   **{f"pages_{k}": ",".join(str(i + 1) for i in v) for k, v in st_pages.items()})
    frames = []
    for kind, pages in st_pages.items():
        parts = []
        for i in pages:
            try:
                e = extract_statement_page(d[i], kind, template, i)
            except Exception as ex:
                log.warning("%s p%d %s: %s", doc["ticker"], i + 1, kind, ex)
                continue
            if len(e):
                parts.append(e)
        if not parts:
            log_row[f"identities_{kind}"] = "no rows"
            continue
        e = pd.concat(parts, ignore_index=True)
        e = e[e["code"].notna()].drop_duplicates("code", keep="first")
        e = map_codes(e, kind, template)
        idres = {}
        for col in ("current", "prior"):
            e = arbitrate(e, kind, col, template)
            res = identity_checks(dict(zip(e["code"], e[col])), kind, template)
            idres[col] = res
            ok, bad = involved_codes(res)
            agree_n = e[f"{col}_agree"].str.extract(r"^(\d)")[0].astype(float)
            e[f"{col}_confidence"] = [
                "high" if (c in ok and c not in bad) or (n >= 3 and c not in bad) else
                "medium" if (n == 2 and c not in bad) else "low"
                for c, n in zip(e["code"], agree_n.fillna(0))]
            e[f"{col}_verification"] = ["identity_verified" if (c in ok and c not in bad) else
                                        "ocr_consensus" if (n >= 3 and c not in bad) else "unverified"
                                        for c, n in zip(e["code"], agree_n.fillna(0))]
        log_row[f"identities_{kind}"] = "; ".join(f"{col}:{r['identity']}:{r['status']}"
                                                   for col, rs in idres.items() for r in rs)
        e["statement"] = kind
        frames.append(e)
    if not frames:
        return pd.DataFrame(), log_row
    e = pd.concat(frames, ignore_index=True)
    # cross-statement checks: IS 23 (interest expense) vs CF 06 add-back; IS 50 vs CF 01
    for col in ("current", "prior"):
        def val(kind, code):
            v = e.loc[(e["statement"] == kind) & (e["code"] == code), col]
            return v.iloc[0] if len(v) and pd.notna(v.iloc[0]) else None
        for (k1, c1), (k2, c2), nm in ((("incomestatement", "23"), ("cashflow", "06"), "IS23=CF06"),
                                         (("incomestatement", "50"), ("cashflow", "01"), "IS50=CF01")):
            a, b = val(k1, c1), val(k2, c2)
            status = "not_testable" if a is None or b is None else ("pass" if abs(abs(a) - abs(b)) <= 2 else "fail")
            log_row[f"cross_{nm}_{col}"] = status
            if status == "pass":
                for k, c in ((k1, c1), (k2, c2)):
                    m = (e["statement"] == k) & (e["code"] == c)
                    e.loc[m, f"{col}_confidence"] = "high"
                    e.loc[m, f"{col}_verification"] = "cross_statement_verified"
    # issuer name as printed on the first statement page (for mislinked-document checks)
    first = next((i for k in ("balancesheet", "incomestatement", "cashflow") for i in st_pages[k][:1]), None)
    if first is not None:
        line = next((l.strip() for l in heads[first][0].splitlines() if l.strip()), "")
        log_row["issuer_name_printed"] = line[:120]
    rows = []
    for _, r in e.iterrows():
        for col, yr in (("current", fy), ("prior", fy - 1)):
            rows.append({
                "ticker": doc["ticker"], "fiscal_year": yr, "period_role": col,
                "report_fiscal_year": fy, "statement": r["statement"],
                "statement_type": printed if printed in ("separate", "consolidated") else doc["statement_type"],
                "statement_type_label": doc["statement_type"], "scope_printed": printed,
                "audit_status": doc["audit_status"], "template": template, "code": r["code"],
                "canonical": r["canonical"], "label_check": r["label_check"],
                "original_item_label": r["original_item_label"], "value": r[col],
                "original_unit": unit, "unit_multiplier": mult,
                "value_vnd": r[col] * mult if pd.notna(r[col]) else None,
                "ocr_agreement": r[f"{col}_agree"], "ocr_raw": r[f"{col}_raw"],
                "identity_repair": r.get(f"{col}_repair"), "extraction_confidence": r[f"{col}_confidence"],
                "verification_status": r[f"{col}_verification"], "page_number": r["page_number"],
                "source_provider": "cafef_document", "source_document": doc["local_path"],
                "source_url": doc["document_url"], "checksum": doc["sha256"], "extracted_at": now_utc()})
    return pd.DataFrame(rows), log_row


def _work(doc: dict) -> str:
    import os
    os.environ["OMP_THREAD_LIMIT"] = "1"
    doc = pd.Series(doc)
    out = OUT_DIR / f"{doc['sha256']}.parquet"
    try:
        df, lr = process(doc)
    except Exception as ex:
        return f"FAILED {doc['ticker']} {doc['fiscal_year']}: {ex}"
    (df if len(df) else pd.DataFrame({"empty": [True]})).to_parquet(out, index=False)
    pd.DataFrame([lr]).to_parquet(OUT_DIR / "logs" / f"{doc['sha256']}.parquet", index=False)
    return (f"{doc['ticker']} FY{doc['fiscal_year']} {doc['statement_type']}: {len(df)} values; "
            f"scope printed={lr.get('scope_printed')}")


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(METADATA / "document_manifest.csv", dtype=str)
    man = man[(man["file_format"] == "pdf") & (man["download_status"] == "ok") & man["duplicate_of"].isna()]
    if a.tickers:
        man = man[man["ticker"].isin(a.tickers)]
    man = man.head(a.limit) if a.limit else man
    todo = [r.to_dict() for _, r in man.iterrows() if not (OUT_DIR / f"{r['sha256']}.parquet").exists()]
    log.info("%d documents to process with %d workers", len(todo), a.workers)
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(_work, d) for d in todo]):
            log.info("%s", f.result())
    # combine (legacy CSV log from the single-process run is kept as is)
    logs = [pd.read_parquet(f) for f in (OUT_DIR / "logs").glob("*.parquet")]
    old = METADATA / "extraction_log.csv"
    lg = pd.concat(([pd.read_csv(old)] if old.exists() else []) + logs, ignore_index=True)
    lg.drop_duplicates("sha256", keep="last").to_csv(METADATA / "extraction_log.csv", index=False)
    parts = [pd.read_parquet(f) for f in OUT_DIR.glob("*.parquet")]
    parts = [p for p in parts if "ticker" in p]
    if parts:
        allx = pd.concat(parts, ignore_index=True)
        allx.to_parquet(PROCESSED / "extracted_financial_statements.parquet", index=False)
        log.info("extracted_financial_statements: %d values from %d documents", len(allx), allx["checksum"].nunique())


if __name__ == "__main__":
    main()
