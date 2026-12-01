"""Pilot feasibility report for the free-source design (section 9).

reports/research_feasibility_report.html
Per-reform verdict rules (fixed before the final pilot numbers were computed):

  ND20/2017 tightening   GO              P0 coverage (verified) >= 80% of pilot firm-years 2014-2016
                                         AND 2017 exposure defined for >= 70% of non-financial pilot firms
                                         AND OCR gold-sample accuracy on P0 items >= 95%
                                         AND scope verifiable (disclosure) for >= 30% of exposed firms
                         CONDITIONAL GO  pre-period coverage >= 50% and exposure defined >= 50%
                         NO-GO           otherwise
  ND68/2020 relaxation   same as above, plus net-interest components observed for >= 60% of 2017-2018
                         firm-years; capped at CONDITIONAL GO (COVID-19 coincides with the reform)
  ND20/2025              NO-GO at present: at most one post year (FY2025) observable on 2026-12-01
  CIT Law 67/2025, ND320/2025, ND255/2026   NO-GO (not assessable): interest-cap content unverified and
                         no post-reform annual statements published yet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import METADATA, PROCESSED, REPORTS, now_utc
from src.reporting import Report

P0 = ["interest_expense", "operating_profit", "pretax_profit", "depreciation_amortization", "financial_income",
      "current_tax_expense", "cash_tax_paid", "capex_purchase", "total_assets", "short_term_borrowings",
      "long_term_borrowings", "cash_equivalents", "operating_cash_flow"]
VERIFIED = ["cross_report_verified", "identity_verified", "cross_statement_verified"]


def _read(p):
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def main():
    rep = Report("Research Feasibility Report: Free-Source Pilot",
                 f"Generated {now_utc()}. Data budget 0 VND. Pilot evidence only; no causal estimates.")
    pilot = pd.read_csv(METADATA / "pilot_free.csv")
    a = _read(PROCESSED / "annual_financial_separate.parquet")
    c = _read(PROCESSED / "annual_financial_consolidated.parquet")
    prov = _read(PROCESSED / "value_provenance_annual.parquet")
    panel = _read(PROCESSED / "research_panel_annual.parquet")
    td = _read(PROCESSED / "tax_specific_variables_disclosed.parquet")
    man = pd.read_csv(METADATA / "document_manifest.csv")
    n_firms = pilot["ticker"].nunique()

    rep.h2("1. Sample actually obtained")
    fs = man[man["document_type"] == "financial_statement"]
    rep.table(pd.DataFrame([{
        "pilot_firms": n_firms, "firms_with_separate_values": a["ticker"].nunique() if len(a) else 0,
        "separate_firm_years": len(a), "consolidated_firm_years": len(c), "firm_quarters": 0,
        "documents_downloaded": fs["sha256"].nunique(),
        "share_separate_documents": round(float((fs["statement_type"] != "consolidated").mean()), 3),
        "years_covered": f"{int(a['fiscal_year'].min())}-{int(a['fiscal_year'].max())}" if len(a) else ""}]),
        "Firm-quarters: quarterly statements were listed (latest Q3/2026) but not downloaded in the pilot.")

    rep.h2("2. P0 variable coverage (separate statements, pilot firms x 2013-2025)")
    grid = n_firms * 13
    ps = prov[prov["statement_type"] == "separate"] if len(prov) else prov
    cov = []
    for v in P0 + ["deposit_lending_interest_income_combined", "deposit_interest_income", "lending_interest_income"]:
        p = ps[ps["canonical"] == v] if len(ps) else ps
        cov.append({"variable": v, "observed": int(p["value_final"].notna().sum()) if len(p) else 0, "grid": grid,
                    "verified": int(p["verification_status"].isin(VERIFIED).sum()) if len(p) else 0,
                    "conflicts": int((p["verification_status"] == "restated_or_ocr_conflict").sum()) if len(p) else 0})
    cov = pd.DataFrame(cov)
    cov["coverage"] = cov["observed"] / grid
    cov["verified_share_of_observed"] = cov["verified"] / cov["observed"].replace(0, np.nan)
    rep.table(cov)

    rep.h2("3. Treatment identification")
    reg = pd.read_csv(REPORTS / "treatment_scope_firm_year.csv") if (REPORTS / "treatment_scope_firm_year.csv").exists() else pd.DataFrame()
    s = td[td["statement_type"] == "separate"] if len(td) else td
    rep.table(pd.DataFrame([{
        "firms_scope_verified_any_year": reg.loc[reg["scope_class"] == "VERIFIED_IN_SCOPE", "ticker"].nunique() if len(reg) else 0,
        "firms_disclosing_nondeductible_interest": s.loc[s["current_year_nondeductible_interest"] > 0, "ticker"].nunique() if len(s) else 0,
        "firms_disclosing_carryforward": s.loc[s["tax_disclosure_quality"].str.contains("table", na=False), "ticker"].nunique() if len(s) else 0,
        "firms_proxy_only": (reg.groupby("ticker")["scope_class"].agg(lambda x: set(x) <= {"PROXY_IN_SCOPE", "UNKNOWN"} and "PROXY_IN_SCOPE" in set(x)).sum()) if len(reg) else 0,
        "firms_unknown_all_years": (reg.groupby("ticker")["scope_class"].agg(lambda x: set(x) == {"UNKNOWN"}).sum()) if len(reg) else 0,
        "pilot_firms": n_firms}]),
        "Firms with no evidence are UNKNOWN, never out of scope.")

    rep.h2("4. OCR accuracy on the gold-standard sample")
    oa = REPORTS / "ocr_audit_results.csv"
    acc = np.nan
    if oa.exists():
        o = pd.read_csv(oa)
        o = o[o["result"] != "needs_manual"]
        acc = float(o["result"].isin(["correct", "correct_absent"]).mean()) if len(o) else np.nan
        rep.table(o.groupby(["canonical", "result"]).size().unstack(fill_value=0).reset_index(),
                  f"Audited cells: {len(o)}; accuracy (correct incl. correctly absent): {acc:.3f}")
    else:
        rep.note("Gold-standard audit not yet scored.")

    rep.h2("5. CAPEX measurability")
    if len(panel):
        pp = panel[panel["fiscal_year"].between(2014, 2025)]
        capex = pd.DataFrame([{"firm_years": len(pp), "capex_cash_flow": int(pp["investment"].notna().sum()),
                               "alt_ppe_plus_da": int(pp["investment_alt_ppe_da"].notna().sum()),
                               "alt_gross_plus_cip": int(pp["investment_alt_gross_cip"].notna().sum()),
                               "corr_capex_vs_alt_ppe_da": pp[["investment", "investment_alt_ppe_da"]].corr().iloc[0, 1]}])
        rep.table(capex, "Balance-sheet alternatives are sensitivity measures only.")

    rep.h2("6. Predicted versus disclosed non-deductible interest")
    mvs = REPORTS / "measurement_validation_summary.csv"
    if mvs.exists():
        rep.table(pd.read_csv(mvs))
        rep.table(pd.read_csv(REPORTS / "measurement_validation.csv"), "Per firm-year comparison.")

    rep.h2("7. Disclosure selection")
    if (REPORTS / "disclosure_selection.csv").exists():
        rep.table(pd.read_csv(REPORTS / "disclosure_selection.csv"))
        rep.table(pd.read_csv(REPORTS / "disclosure_balance.csv"),
                  "Disclosing firms are not used as the main causal sample without modelling selection.")

    rep.h2("8. Verdict by reform")
    pre = cov.set_index("variable")
    prov_pre = ps[ps["fiscal_year"].between(2014, 2016)] if len(ps) else ps
    pre_cov = (prov_pre[prov_pre["canonical"].isin(P0)]["verification_status"].isin(VERIFIED).sum()
               / max(1, n_firms * 3 * len(P0))) if len(prov_pre) else 0
    nf = panel.drop_duplicates("ticker") if len(panel) else panel
    exp17 = float(nf["exposure_tightening_2017"].notna().mean()) if len(nf) else 0
    exp20 = float(nf["exposure_relaxation_2020"].notna().mean()) if len(nf) else 0
    p1718 = panel[panel["fiscal_year"].between(2017, 2018)] if len(panel) else panel
    ni = float(p1718["net_interest"].notna().mean()) if len(p1718) else 0
    exposed = nf[nf.get("exposure_tightening_2017", pd.Series(dtype=float)) > 0]["ticker"] if len(nf) else []
    ver = reg.loc[reg["scope_class"] == "VERIFIED_IN_SCOPE", "ticker"].unique() if len(reg) else []
    scope_share = (len(set(exposed) & set(ver)) / max(1, len(set(exposed)))) if len(exposed) else 0
    def verdict(cov_ok, exp, extra_ok=True, cap=None):
        if cov_ok >= 0.8 and exp >= 0.7 and (acc >= 0.95 if not np.isnan(acc) else False) and scope_share >= 0.3 and extra_ok:
            v = "GO"
        elif cov_ok >= 0.5 and exp >= 0.5:
            v = "CONDITIONAL GO"
        else:
            v = "NO-GO"
        return "CONDITIONAL GO" if cap == "CONDITIONAL GO" and v == "GO" else v
    vt = pd.DataFrame([
        {"reform": "ND20/2017 tightening", "verified P0 coverage 2014-16": round(pre_cov, 3), "exposure defined": round(exp17, 3),
         "OCR accuracy": acc, "scope verified among exposed": round(scope_share, 3), "verdict": verdict(pre_cov, exp17)},
        {"reform": "ND68/2020 relaxation (TY2019)", "verified P0 coverage 2014-16": round(pre_cov, 3), "exposure defined": round(exp20, 3),
         "OCR accuracy": acc, "scope verified among exposed": round(scope_share, 3),
         "net interest observed 2017-18": round(ni, 3), "verdict": verdict(pre_cov, exp20, ni >= 0.6, cap="CONDITIONAL GO")},
        {"reform": "ND20/2025 (bank-loan RP exclusion, TY2024)", "verdict": "NO-GO (now): <=1 audited post year; legal details UNVERIFIED"},
        {"reform": "CIT Law 67/2025 + ND320/2025; ND255/2026", "verdict": "NO-GO (not assessable): cap content unverified; no post-reform annual FS"}])
    rep.table(vt)
    rep.note("A GO requires all conditions; verdicts concern data feasibility of the design, not the existence "
             "of an effect. Pilot n is small; these rates are indicative and must be re-estimated after scaling.")
    rep.save(REPORTS / "research_feasibility_report.html")
    vt.to_csv(REPORTS / "reform_verdicts.csv", index=False)
    cov.to_csv(REPORTS / "p0_coverage_pilot.csv", index=False)
    print(vt.to_string(index=False))


if __name__ == "__main__":
    main()
