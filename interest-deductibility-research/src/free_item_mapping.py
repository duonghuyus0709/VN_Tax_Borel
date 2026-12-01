"""financial_item_mapping.csv for the free-source (PDF) layer.

Mapping key: (template, statement, VAS line code) -> canonical variable.
Status
  VERIFIED     label keyword matched on >= 90% of extracted rows with that code and >= 5 rows
  UNVERIFIED   fewer rows, or lower label agreement (reason given)
  NOT_FOUND    code never extracted from any document
The FiinQuant rows (all UNVERIFIED, service expired) are kept in a separate file:
data/metadata/financial_item_mapping_fiinquant.csv
"""
from __future__ import annotations

import shutil

import pandas as pd

from src.common import METADATA, PROCESSED
from src.pdf_extract import CODEMAP


def main():
    fq = METADATA / "financial_item_mapping.csv"
    fq_keep = METADATA / "financial_item_mapping_fiinquant.csv"
    if fq.exists() and not fq_keep.exists():
        shutil.copy(fq, fq_keep)
    x = pd.read_parquet(PROCESSED / "extracted_financial_statements.parquet")
    x = x[x["period_role"] == "current"]
    stats = x.groupby(["template", "statement", "code"]).agg(
        n_rows=("label_check", "size"), label_match_rate=("label_check", lambda s: float(s.fillna(False).mean())),
        n_docs=("checksum", "nunique"), example_label=("original_item_label", "first")).reset_index()
    rows = []
    for (stmt, tmpl), cmap in CODEMAP.items():
        for code, (canon, kws) in cmap.items():
            s = stats[(stats["template"] == tmpl) & (stats["statement"] == stmt) & (stats["code"] == code)]
            if s.empty:
                status, reason, n, rate, ex = "NOT_FOUND", "code not extracted from any processed document", 0, None, None
            else:
                n, rate, ex = int(s["n_rows"].iloc[0]), float(s["label_match_rate"].iloc[0]), s["example_label"].iloc[0]
                if n >= 5 and rate >= 0.9:
                    status, reason = "VERIFIED", ""
                else:
                    status = "UNVERIFIED"
                    reason = f"label keyword match {rate:.0%} on {n} rows (threshold 90% and >=5 rows)"
            rows.append({"canonical": canon, "source_provider": "pdf_ocr (issuer FS via CafeF documents)",
                         "template": tmpl, "statement": stmt, "vas_line_code": code,
                         "label_keywords_required": " | ".join(kws), "n_extracted_rows": n,
                         "label_match_rate": rate, "example_original_label": ex, "status": status,
                         "reason": reason})
    out = pd.DataFrame(rows)
    out.to_csv(METADATA / "financial_item_mapping.csv", index=False)
    return out


if __name__ == "__main__":
    main()
