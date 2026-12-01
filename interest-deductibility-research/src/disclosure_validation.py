"""Disclosure selection bias (section 4) and measurement validation (section 5).

Outputs
  reports/disclosure_selection.csv          disclosure rates by year / size / leverage / auditor / statement type
  reports/disclosure_balance.csv            disclosers vs non-disclosers (pre-determined characteristics)
  reports/measurement_validation.csv        predicted vs disclosed non-deductible interest, per firm-year
  reports/measurement_validation_summary.csv MAE, median AE, mean relative error
The simulation formula is NOT tuned to the disclosed values.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

from src.common import INTERIM, PROCESSED, REPORTS, get_logger
from src.pdf_extract import strip

log = get_logger("disclosure_validation")
AUDITORS = {"KPMG": r"\bkpmg\b", "Deloitte": r"deloitte", "EY": r"ernst\s*&?\s*young|\bey\b viet nam|\bey vietnam",
            "PwC": r"pricewaterhouse|\bpwc\b", "Grant Thornton": r"grant thornton", "BDO": r"\bbdo\b",
            "AASC": r"\baasc\b", "A&C": r"\ba\s*&\s*c\b", "AFC": r"\bafc\b", "UHY": r"\buhy\b",
            "Crowe": r"crowe", "Mazars": r"mazars|forvis", "RSM": r"\brsm\b", "Nexia": r"nexia",
            "VACO": r"\bvaco\b", "CPA VIETNAM": r"cpa viet ?nam", "An Viet": r"an viet", "PKF": r"\bpkf\b",
            "Moore": r"moore"}
BIG4 = {"KPMG", "Deloitte", "EY", "PwC"}


def auditor_of(sha: str) -> str | None:
    txt = ""
    for i in range(1, 9):
        f = INTERIM / "ocr_text" / sha / f"p{i:03d}.txt"
        if f.exists():
            txt += " " + f.read_text(encoding="utf-8")
    a = strip(txt)
    hits = [k for k, p in AUDITORS.items() if re.search(p, a)]
    return hits[0] if hits else None


def selection(td: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = td.merge(panel, on=["ticker", "fiscal_year"], how="left")
    d["auditor"] = d["checksum"].map(auditor_of)
    d["big4"] = d["auditor"].isin(BIG4).map({True: "Big4", False: "non-Big4"}).where(d["auditor"].notna(), "unknown")
    d["size_tercile"] = pd.qcut(d["firm_size"], 3, labels=["small", "mid", "large"]) if d["firm_size"].notna().sum() >= 3 else np.nan
    d["leverage_tercile"] = pd.qcut(d["leverage"].rank(method="first"), 3, labels=["low", "mid", "high"]) if d["leverage"].notna().sum() >= 3 else np.nan
    post = d[d["fiscal_year"] >= 2017].copy()
    pred_col = "predicted_nondeductible_interest"
    post["predicted_binding"] = post[pred_col] > 0
    rows = []
    for dim in ["fiscal_year", "size_tercile", "leverage_tercile", "big4", "statement_type", "predicted_binding"]:
        g = post.groupby(dim, observed=True)["tax_disclosure_flag"].agg(["mean", "count"]).reset_index()
        g = g.rename(columns={dim: "level", "mean": "disclosure_rate", "count": "firm_years"})
        g.insert(0, "dimension", dim)
        rows.append(g)
    cond = post[post["predicted_binding"] == True]  # noqa: E712
    rows.append(pd.DataFrame([{"dimension": "conditional", "level": "predicted non-deductible > 0",
                               "disclosure_rate": cond["tax_disclosure_flag"].mean(), "firm_years": len(cond)}]))
    sel = pd.concat(rows, ignore_index=True)
    # balance: disclosing firms (any year) vs never-disclosing, pre-2017 characteristics
    ever = post.groupby("ticker")["tax_disclosure_flag"].max()
    base = d[d["fiscal_year"].between(2014, 2016)].groupby("ticker")[
        ["firm_size", "leverage", "interest_to_ebitda_old", "tangibility", "roa"]].mean()
    base["discloser"] = ever.reindex(base.index)
    bal = []
    for c in ["firm_size", "leverage", "interest_to_ebitda_old", "tangibility", "roa"]:
        a, b = base.loc[base["discloser"] == 1, c].dropna(), base.loc[base["discloser"] == 0, c].dropna()
        sd = np.sqrt((a.var() + b.var()) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        p = stats.mannwhitneyu(a, b).pvalue if len(a) >= 2 and len(b) >= 2 else np.nan
        bal.append({"variable": c, "mean_disclosers": a.mean(), "mean_non_disclosers": b.mean(),
                    "std_diff": (a.mean() - b.mean()) / sd if sd and sd > 0 else np.nan,
                    "n_disclosers": len(a), "n_non_disclosers": len(b), "mann_whitney_p": p,
                    "note": "baseline 2014-2016 means; small-sample test, low power"})
    return sel, pd.DataFrame(bal)


def measurement(td: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = td.merge(panel, on=["ticker", "fiscal_year"], how="inner")
    m = m[m["current_year_nondeductible_interest"].notna() & m["predicted_nondeductible_interest"].notna()].copy()
    m["actual"] = m["current_year_nondeductible_interest"]
    m["predicted"] = m["predicted_nondeductible_interest"]
    m["abs_error"] = (m["predicted"] - m["actual"]).abs()
    m["rel_error"] = m["abs_error"] / m["actual"].where(m["actual"] > 0)
    m["likely_causes"] = ("accounting operating profit vs tax-return EBITDA; capitalised interest excluded from IS "
                          "interest; exempt loans (ODA/preferential) not identifiable; tax finalisation changes; "
                          "OCR error in components")
    keep = ["ticker", "fiscal_year", "rule_applied", "actual", "cyni_verification", "predicted", "abs_error",
            "rel_error", "exposure_case", "gross_interest", "ebitda_old_proxy", "net_interest", "ebitda_new_proxy",
            "net_interest_basis", "likely_causes"]
    m = m[[c for c in keep if c in m]]
    summ = pd.DataFrame([{"n_firm_years": len(m), "n_firms": m["ticker"].nunique() if len(m) else 0,
                          "MAE_VND": m["abs_error"].mean() if len(m) else np.nan,
                          "median_AE_VND": m["abs_error"].median() if len(m) else np.nan,
                          "mean_relative_error": m["rel_error"].mean() if len(m) else np.nan,
                          "median_relative_error": m["rel_error"].median() if len(m) else np.nan,
                          "corr_predicted_actual": m[["predicted", "actual"]].corr().iloc[0, 1] if len(m) > 2 else np.nan}])
    return m, summ


def main():
    td = pd.read_parquet(PROCESSED / "tax_specific_variables_disclosed.parquet")
    td = td[td["statement_type"] == "separate"]
    tax = pd.read_parquet(PROCESSED / "research_panel_annual.parquet")
    # simulated disallowance under the rule in force for the tax year
    tax["rule_applied"] = np.where(tax["fiscal_year"].between(2017, 2018), "ND20 20% gross",
                                   np.where(tax["fiscal_year"] >= 2019, "ND68/132 30% net", "none (pre-2017)"))
    tax["predicted_nondeductible_interest"] = np.where(
        tax["fiscal_year"].between(2017, 2018), tax["nondeductible_old"],
        np.where(tax["fiscal_year"] >= 2019, tax["nondeductible_new"], np.nan))
    cols = ["ticker", "fiscal_year", "firm_size", "leverage", "interest_to_ebitda_old", "tangibility", "roa",
            "predicted_nondeductible_interest", "rule_applied", "exposure_case", "gross_interest", "ebitda_old_proxy",
            "net_interest", "ebitda_new_proxy", "net_interest_basis"]
    panel = tax[[c for c in cols if c in tax]]
    sel, bal = selection(td, panel)
    sel.to_csv(REPORTS / "disclosure_selection.csv", index=False)
    bal.to_csv(REPORTS / "disclosure_balance.csv", index=False)
    mv, ms = measurement(td, panel)
    mv.to_csv(REPORTS / "measurement_validation.csv", index=False)
    ms.to_csv(REPORTS / "measurement_validation_summary.csv", index=False)
    log.info("selection rows %d; measurement firm-years %d", len(sel), len(mv))


if __name__ == "__main__":
    main()
