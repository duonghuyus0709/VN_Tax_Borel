"""Notes extraction: full-text OCR cache + evidence search for tax-scope and
interest-related disclosures.

Outputs
  data/interim/ocr_text/<sha256>/p###.txt               page text (cache / checkpoint)
  data/processed/note_evidence.parquet                   every matched evidence line
  data/processed/extracted_related_party_transactions.parquet   RP lines with amounts
Every row carries: source_document, page_number, verbatim evidence line, matched rule,
parsed amounts (current, prior) when the line has them, and extraction_confidence.

Nothing is inferred: a firm with no match is 'not_found_in_document', never 'out of scope'.
"""
from __future__ import annotations

import argparse
import re

import pandas as pd
import pymupdf

from src.common import INTERIM, METADATA, PROCESSED, ROOT, get_logger, now_utc
from src.pdf_extract import _png, parse_amount, strip, tess

log = get_logger("extract_notes")
TXT = INTERIM / "ocr_text"

# rule -> (accent-free regex, evidence group)
RULES = {
    "decree_20_2017": (r"20\s*/\s*2017\s*/\s*n[dđ]\s*-?\s*cp", "tax_scope"),
    "decree_68_2020": (r"68\s*/\s*2020\s*/\s*n[dđ]\s*-?\s*cp", "tax_scope"),
    "decree_132_2020": (r"132\s*/\s*2020\s*/\s*n[dđ]\s*-?\s*cp", "tax_scope"),
    "decree_20_2025": (r"20\s*/\s*2025\s*/\s*n[dđ]\s*-?\s*cp", "tax_scope"),
    "tax_related_party_txn": (r"giao dich lien ket", "tax_scope"),
    "nondeductible_interest": (r"(chi phi )?lai vay (khong duoc (tru|khau tru)|vuot)|khong duoc tru.{0,30}lai vay|lai vay.{0,40}khong duoc tru", "tax_scope"),
    "interest_carryforward": (r"lai vay.{0,40}chuyen (sang|tiep)|chuyen sang.{0,30}lai vay", "tax_scope"),
    "deposit_interest_income": (r"^\W*lai tien gui", "financial_income"),
    "lending_interest_income": (r"^\W*lai cho vay", "financial_income"),
    "deposit_and_lending_interest": (r"^\W*lai tien gui.{0,6}(va|,).{0,6}(lai )?cho vay", "financial_income"),
    "capitalized_interest": (r"von hoa.{0,60}(chi phi di vay|lai vay)|(chi phi di vay|lai vay).{0,60}von hoa", "borrowing_cost"),
    "related_party_section": (r"(giao dich|nghiep vu).{0,25}(cac )?ben lien quan", "related_party"),
    "related_party_loan": (r"(vay|cho vay|lai vay).{0,80}ben lien quan|ben lien quan.{0,80}(vay|cho vay|lai vay)", "related_party"),
    "loan_guarantee": (r"bao lanh.{0,60}(khoan vay|vay)|(khoan vay|vay).{0,60}bao lanh", "related_party"),
}
AMT = re.compile(r"\(?\d{1,3}(?:[.,]\d{3}){2,}\)?")


def page_texts(doc_row) -> dict[int, str]:
    sha = doc_row["sha256"]
    out_dir = TXT / sha
    out_dir.mkdir(parents=True, exist_ok=True)
    d = pymupdf.open(ROOT / doc_row["local_path"])
    texts = {}
    for i in range(d.page_count):
        f = out_dir / f"p{i + 1:03d}.txt"
        if f.exists():
            texts[i + 1] = f.read_text(encoding="utf-8")
            continue
        pg = d[i]
        t = pg.get_text("text")
        if len(t.strip()) < 100:
            t = tess(_png(pg, 300), lang="vie", psm=4)
        f.write_text(t, encoding="utf-8")
        texts[i + 1] = t
    return texts


def scan(doc_row, texts: dict[int, str]) -> list[dict]:
    rows = []
    for pno, t in texts.items():
        lines = [l for l in t.splitlines() if l.strip()]
        for li, line in enumerate(lines):
            a = strip(line)
            for rule, (pat, grp) in RULES.items():
                if re.search(pat, a):
                    amts = [parse_amount(x) for x in AMT.findall(line)]
                    amts = [x for x in amts if x is not None]
                    ctx = " / ".join(lines[max(0, li - 1): li + 2])
                    rows.append({
                        "ticker": doc_row["ticker"], "report_fiscal_year": int(doc_row["fiscal_year"]),
                        "statement_type": doc_row["statement_type"], "rule": rule, "evidence_group": grp,
                        "page_number": pno, "evidence_line": line.strip()[:400], "evidence_context": ctx[:800],
                        "amount_current": amts[0] if len(amts) >= 1 else None,
                        "amount_prior": amts[1] if len(amts) >= 2 else None,
                        "extraction_confidence": "low" if amts else "text_only",
                        "source_document": doc_row["local_path"], "source_url": doc_row["document_url"],
                        "checksum": doc_row["sha256"], "extracted_at": now_utc()})
    return rows


EV_DIR = INTERIM / "note_evidence"


def _work(doc: dict) -> str:
    import os
    os.environ["OMP_THREAD_LIMIT"] = "1"
    texts = page_texts(doc)
    r = scan(doc, texts) or [{"ticker": doc["ticker"], "report_fiscal_year": int(doc["fiscal_year"]),
                              "statement_type": doc["statement_type"], "rule": "no_match", "checksum": doc["sha256"],
                              "source_document": doc["local_path"], "extracted_at": now_utc()}]
    pd.DataFrame(r).to_parquet(EV_DIR / f"{doc['sha256']}.parquet", index=False)
    return f"{doc['ticker']} FY{doc['fiscal_year']}: {len(texts)} pages, {len(r)} evidence lines"


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--statement-type", default="separate")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    EV_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(METADATA / "document_manifest.csv", dtype=str)
    man = man[(man["file_format"] == "pdf") & (man["download_status"] == "ok") & man["duplicate_of"].isna()
              & (man["statement_type"] == a.statement_type)]
    if a.tickers:
        man = man[man["ticker"].isin(a.tickers)]
    if a.years:
        man = man[man["fiscal_year"].astype(int).isin(a.years)]
    todo = [r.to_dict() for _, r in man.iterrows() if not (EV_DIR / f"{r['sha256']}.parquet").exists()]
    log.info("%d documents to scan with %d workers", len(todo), a.workers)
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(_work, d) for d in todo]):
            try:
                log.info("%s", f.result())
            except Exception as e:
                log.error("FAILED: %s", e)
    parts = [pd.read_parquet(f) for f in EV_DIR.glob("*.parquet")]
    if parts:
        allr = pd.concat(parts, ignore_index=True)
        allr.to_parquet(PROCESSED / "note_evidence.parquet", index=False)
        allr[allr.get("evidence_group") == "related_party"].to_parquet(
            PROCESSED / "extracted_related_party_transactions.parquet", index=False)
        log.info("note_evidence: %d rows from %d documents", len(allr), allr["checksum"].nunique())


if __name__ == "__main__":
    main()
