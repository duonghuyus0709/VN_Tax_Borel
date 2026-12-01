"""Section 11 pilot assessment metrics (computed from actual outputs only).

Output: reports/pilot_assessment.csv (metric, value, denominator, note)
"""
from __future__ import annotations

import pandas as pd

from src.common import METADATA, PROCESSED, REPORTS


def main() -> pd.DataFrame:
    man = pd.read_csv(METADATA / "document_manifest.csv")
    pilot = pd.read_csv(METADATA / "pilot_free.csv")
    a = pd.read_parquet(PROCESSED / "annual_financial_separate.parquet")
    prov = pd.read_parquet(PROCESSED / "value_provenance_annual.parquet")
    reg = pd.read_csv(REPORTS / "treatment_evidence_register.csv") if (REPORTS / "treatment_evidence_register.csv").exists() else pd.DataFrame()
    tax = pd.read_parquet(PROCESSED / "tax_specific_variables.parquet") if (PROCESSED / "tax_specific_variables.parquet").exists() else pd.DataFrame()
    firms = pilot["ticker"].nunique()
    rows = []
    def add(m, v, d=None, note=""):
        rows.append({"metric": m, "value": v, "denominator": d, "note": note})
    fs = man[man["document_type"] == "financial_statement"]
    add("pilot firms", firms)
    add("financial-statement documents downloaded", fs["sha256"].nunique())
    add("  of which PDF", int((fs["file_format"] == "pdf").sum()))
    add("  of which scanned (no text layer)", int((fs["has_text_layer"] == False).sum()), int((fs["file_format"] == "pdf").sum()))  # noqa: E712
    add("  of which archives (rar/zip, not processed)", int(fs["file_format"].isin(["rar", "zip"]).sum()))
    for lo, hi, lab in ((2013, 2016, "pre-2017 (2013-2016)"), (2017, 2019, "pre-2020 (2017-2019)")):
        f = a[a["fiscal_year"].between(lo, hi) & a.get("total_assets", pd.Series(index=a.index)).notna()]["ticker"].nunique()
        add(f"firms with separate total assets {lab}", f, firms)
    add("separate firm-years with any extracted value", len(a))
    key = ["interest_expense", "depreciation_amortization", "capex_purchase", "operating_profit", "pretax_profit",
           "total_assets", "short_term_borrowings", "long_term_borrowings", "cash_equivalents", "current_tax_expense",
           "cash_tax_paid", "operating_cash_flow", "financial_income", "deposit_interest_income",
           "lending_interest_income", "deposit_lending_interest_income_combined", "tax_nondeductible_interest_disclosed"]
    grid = len(pilot) * len(range(2013, 2026))
    for k in key:
        n = int(a[k].notna().sum()) if k in a else 0
        p = prov[(prov["statement_type"] == "separate") & (prov["canonical"] == k)]
        ver = int((p["verification_status"].isin(["cross_report_verified", "identity_verified",
                                                   "cross_statement_verified"])).sum())
        add(f"coverage: {k}", n, grid, f"verified values: {ver}")
    ps = prov[prov["statement_type"] == "separate"]
    add("share of separate values verified (identity / cross-statement / cross-report)",
        round(float(ps["verification_status"].isin(["cross_report_verified", "identity_verified",
                                                     "cross_statement_verified"]).mean()), 3), len(ps))
    add("share of separate values in cross-report conflict",
        round(float((ps["verification_status"] == "restated_or_ocr_conflict").mean()), 3), len(ps))
    if len(tax):
        add("firm-years with tax-EBITDA (ND20 proxy) computable", int(tax["ebitda_old_proxy"].notna().sum()), len(tax))
        add("firm-years with net interest computable (ND68)", int(tax["net_interest"].notna().sum()), len(tax))
        f = tax.drop_duplicates("ticker")
        add("firms with 2017 exposure defined (baseline 2016)", int(f["exposure_tightening_2017"].notna().sum()), len(f))
        add("firms with 2020 exposure defined (baseline 2017-18)", int(f["exposure_relaxation_2020"].notna().sum()), len(f))
    if len(reg):
        for c, n in reg["evidence_class"].value_counts().items():
            add(f"treatment register firm-years: {c}", int(n), len(reg))
        add("firms with VERIFIED_IN_SCOPE in any year", reg.loc[reg["evidence_class"] == "VERIFIED_IN_SCOPE", "ticker"].nunique(), firms)
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "pilot_assessment.csv", index=False)
    return out


if __name__ == "__main__":
    print(main().to_string(index=False))
