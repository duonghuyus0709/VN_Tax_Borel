"""OCR gold-standard audit.

Step 1 (prepare):  python -m src.ocr_audit prepare --n-docs 10
   Draws a stratified sample of processed separate statements (strata: scanned vs text layer,
   template QD15 vs TT200, fiscal-year band), re-locates the rows of the audited items on the
   page and writes one composite PNG per document (row crops with captions) plus
   reports/ocr_audit_sheet.csv with the extracted values and empty gold columns.
Step 2 (gold):     a reviewer reads each PNG and fills gold_current / gold_prior /
   gold_present (and notes); values are typed exactly as printed (VND, parentheses as negative).
Step 3 (score):    python -m src.ocr_audit score
   Classifies every audited cell: correct | digit_error | wrong_column (current/prior swapped) |
   wrong_sign | wrong_unit (x1e3/1e6/1e9) | missed (printed but not extracted) |
   spurious (extracted but not printed) | correct_absent | needs_manual
   and writes reports/ocr_audit_results.csv and summary tables.
Accounting-identity pass rates are reported separately and are NOT used as accuracy.
"""
from __future__ import annotations

import argparse
import io
import random

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image, ImageDraw

from src.common import METADATA, PROCESSED, REPORTS, ROOT, INTERIM
from src.pdf_extract import extract_statement_page

AUDIT_DIR = INTERIM / "ocr_audit"
ITEMS = [("incomestatement", "23", "interest_expense"), ("incomestatement", "51", "current_tax_expense"),
         ("incomestatement", "50", "pretax_profit"), ("cashflow", "02", "depreciation_amortization"),
         ("cashflow", "21", "capex_purchase"), ("balancesheet", "270", "total_assets")]


def _band(fy: int) -> str:
    return "<=2016" if fy <= 2016 else "2017-2020" if fy <= 2020 else ">=2021"


def prepare(n_docs: int, seed: int = 20170501):
    # always the current per-document checkpoints (the combined file may be stale)
    x = pd.concat([p for p in (pd.read_parquet(f) for f in (INTERIM / "extracted").glob("*.parquet")) if "ticker" in p])
    man = pd.read_csv(METADATA / "document_manifest.csv", dtype=str)
    x = x[x["statement_type"] == "separate"]
    xp = x[x["period_role"] == "prior"]
    x = x[x["period_role"] == "current"]
    docs = x.drop_duplicates("checksum")[["checksum", "ticker", "report_fiscal_year", "template", "source_document"]]
    docs = docs.merge(man[["sha256", "has_text_layer"]].rename(columns={"sha256": "checksum"}), on="checksum")
    docs["stratum"] = docs["has_text_layer"].map({"True": "text", "False": "scan"}) + "|" + docs["template"] + "|" + \
        docs["report_fiscal_year"].astype(int).map(_band)
    rng = random.Random(seed)
    strata = sorted(docs["stratum"].unique())
    pick = []
    while len(pick) < n_docs and any(len(docs[docs["stratum"] == s]) for s in strata):
        for s in strata:
            pool = docs[(docs["stratum"] == s) & ~docs["checksum"].isin([p["checksum"] for p in pick])]
            if len(pool) and len(pick) < n_docs:
                pick.append(pool.iloc[rng.randrange(len(pool))].to_dict())
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    sheet = []
    for d in pick:
        doc = pymupdf.open(ROOT / d["source_document"])
        e = x[x["checksum"] == d["checksum"]]
        crops = []
        for stmt, code, canon in ITEMS:
            r = e[(e["statement"] == stmt) & (e["code"] == code)]
            rec = {"checksum": d["checksum"], "ticker": d["ticker"], "fiscal_year": int(d["report_fiscal_year"]),
                   "stratum": d["stratum"], "statement": stmt, "code": code, "canonical": canon,
                   "extracted_current": r["value"].iloc[0] if len(r) else np.nan,
                   "extracted_prior": (lambda q: q["value"].iloc[0] if len(q) else np.nan)(
                       xp[(xp["checksum"] == d["checksum"]) & (xp["statement"] == stmt) & (xp["code"] == code)]),
                   "page_number": int(r["page_number"].iloc[0]) if len(r) else None,
                   "gold_present": "", "gold_current": "", "gold_prior": "", "reviewer_note": ""}
            if len(r):
                pg = doc[rec["page_number"] - 1]
                re_ex = extract_statement_page(pg, stmt, d["template"], rec["page_number"] - 1)
                hit = re_ex[re_ex["code"] == code] if len(re_ex) else re_ex
                if len(hit):
                    y0, y1 = float(hit["y0_pt"].iloc[0]) - 6, float(hit["y1_pt"].iloc[0]) + 6
                    clip = pymupdf.Rect(0, max(0, y0), pg.rect.width, min(pg.rect.height, y1))
                    crops.append((f"{canon} [code {code}, p{rec['page_number']}]",
                                  Image.open(io.BytesIO(pg.get_pixmap(dpi=150, clip=clip).tobytes("png")))))
                    rec["image_basis"] = "row_crop"
                else:
                    rec["image_basis"] = "row_not_relocated"
            else:
                rec["image_basis"] = "not_extracted"
            sheet.append(rec)
        if crops:
            W = max(im.width for _, im in crops)
            H = sum(im.height + 24 for _, im in crops)
            canvas = Image.new("RGB", (W, H), "white")
            dr = ImageDraw.Draw(canvas)
            y = 0
            for cap, im in crops:
                dr.text((4, y + 4), cap, fill=(200, 0, 0))
                canvas.paste(im, (0, y + 22))
                y += im.height + 24
            canvas.save(AUDIT_DIR / f"{d['ticker']}_{d['report_fiscal_year']}_{d['checksum'][:8]}.png")
    pd.DataFrame(sheet).to_csv(REPORTS / "ocr_audit_sheet.csv", index=False)
    print(pd.DataFrame(pick)[["ticker", "report_fiscal_year", "stratum"]].to_string(index=False))


def classify(ext, gold, present) -> str:
    if present == "no":
        return "correct_absent" if pd.isna(ext) else "spurious"
    if pd.isna(gold):
        return "needs_manual"
    if pd.isna(ext):
        return "missed"
    if abs(ext - gold) <= 1:
        return "correct"
    if abs(ext + gold) <= 1:
        return "wrong_sign"
    for f in (1e3, 1e6, 1e9):
        if gold and (abs(ext / gold - f) < 1e-6 or abs(gold / ext - f) < 1e-6):
            return "wrong_unit"
    return "digit_error"


def score():
    s = pd.read_csv(REPORTS / "ocr_audit_sheet.csv")
    s["gold_current"] = pd.to_numeric(s["gold_current"], errors="coerce")
    s["gold_prior"] = pd.to_numeric(s["gold_prior"], errors="coerce")
    s["result"] = [classify(e, g, p) for e, g, p in zip(s["extracted_current"], s["gold_current"], s["gold_present"])]
    # wrong column: extracted current equals the gold prior
    wc = s["result"].eq("digit_error") & (s["extracted_current"] - s["gold_prior"]).abs().le(1)
    s.loc[wc, "result"] = "wrong_column"
    s.to_csv(REPORTS / "ocr_audit_results.csv", index=False)
    by_var = s.pivot_table(index="canonical", columns="result", values="ticker", aggfunc="count", fill_value=0)
    by_stratum = s.pivot_table(index="stratum", columns="result", values="ticker", aggfunc="count", fill_value=0)
    by_var.to_csv(REPORTS / "ocr_audit_by_variable.csv")
    by_stratum.to_csv(REPORTS / "ocr_audit_by_stratum.csv")
    print(by_var, "\n", by_stratum)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "score"])
    ap.add_argument("--n-docs", type=int, default=10)
    a = ap.parse_args()
    prepare(a.n_docs) if a.step == "prepare" else score()
