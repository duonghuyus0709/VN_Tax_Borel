"""Section 9: data-quality assurance on the canonical statement tables.

Checks (each yields a table in reports/data_quality_report.html and a row in
data/metadata/qa_results.csv):
  Q1 uniqueness of (ticker, fiscal_year, fiscal_quarter, statement_type, report_version)
  Q2 balance-sheet identity  total_assets = total_liabilities + total_equity
  Q3 tax identity            pretax - current tax - deferred tax = net profit
  Q4 cash-flow identity      CFO + CFI + CFF = net change in cash
  Q5 sub-total containment   ST borrowings <= current liabilities, LT <= non-current,
                             lease liabilities <= borrowings (VAS 320/338 include leases)
  Q6 unit / scale breaks     |log10(TA_t / TA_{t-1})| >= 2 within firm
  Q7 sign profile            share of negative values per variable
  Q8 missingness             value_status by variable x year x statement type x industry
Nothing is corrected here; failures are flagged for review.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import METADATA, PROCESSED, REPORTS, get_logger, now_utc
from src.reporting import Report

log = get_logger("validate_data")
TOL = 0.005
TABLES = ["annual_financial_separate", "annual_financial_consolidated",
          "quarterly_financial_separate", "quarterly_financial_consolidated"]


def _rel_gap(a, b):
    a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    return (a - b).abs() / a.abs().where(a.abs() > 0)


def identity(df, lhs, rhs_terms, name, signs=None):
    if lhs not in df or not all(t in df for t in rhs_terms):
        return {"check": name, "status": "not_testable", "n": 0,
                "missing_inputs": ",".join([c for c in [lhs] + rhs_terms if c not in df])}
    signs = signs or [1] * len(rhs_terms)
    rhs = sum(s * df[t] for s, t in zip(signs, rhs_terms))
    gap = _rel_gap(df[lhs], rhs)
    ok = gap.dropna()
    return {"check": name, "status": "tested", "n": int(len(ok)),
            "share_within_tol": float((ok <= TOL).mean()) if len(ok) else np.nan,
            "n_fail": int((ok > TOL).sum()), "p99_gap": float(ok.quantile(.99)) if len(ok) else np.nan}


def run_table(name: str, df: pd.DataFrame) -> tuple[list[dict], dict]:
    res, detail = [], {}
    key = ["ticker", "fiscal_year", "fiscal_quarter", "statement_type", "report_version"]
    dup = df.duplicated([k for k in key if k in df], keep=False)
    res.append({"check": "Q1 uniqueness", "status": "tested", "n": len(df), "n_fail": int(dup.sum()),
                "share_within_tol": 1 - dup.mean() if len(df) else np.nan})
    dup2 = df.duplicated([k for k in key[:4] if k in df], keep=False)
    res.append({"check": "Q1b one version per firm-period", "status": "tested", "n": len(df),
                "n_fail": int(dup2.sum()), "share_within_tol": 1 - dup2.mean() if len(df) else np.nan})
    res.append(identity(df, "total_assets", ["total_liabilities", "total_equity"], "Q2 TA = TL + TE"))
    # Q3: signs depend on provider convention; test both and report the better-fitting one
    if all(c in df for c in ["pretax_profit", "current_tax_expense", "deferred_tax_expense", "net_profit"]):
        a = identity(df, "net_profit", ["pretax_profit", "current_tax_expense", "deferred_tax_expense"],
                     "Q3 NP = PBT - CIT_cur - CIT_def (costs stored positive)", [1, -1, -1])
        b = identity(df, "net_profit", ["pretax_profit", "current_tax_expense", "deferred_tax_expense"],
                     "Q3 NP = PBT + CIT_cur + CIT_def (costs stored negative)", [1, 1, 1])
        res += [a, b]
    else:
        res.append(identity(df, "net_profit", ["pretax_profit", "current_tax_expense", "deferred_tax_expense"], "Q3 tax identity"))
    if not name.startswith("quarterly"):
        res.append(identity(df, "net_cash_change", ["operating_cash_flow", "investing_cash_flow", "financing_cash_flow"],
                            "Q4 CF identity"))
    for sub, tot, label in (("short_term_borrowings", "current_liabilities", "Q5 STD <= CL"),
                            ("long_term_borrowings", "noncurrent_liabilities", "Q5 LTD <= NCL"),
                            ("short_term_lease_liabilities", "short_term_borrowings", "Q5 ST lease <= ST borrowings"),
                            ("long_term_lease_liabilities", "long_term_borrowings", "Q5 LT lease <= LT borrowings"),
                            ("interest_expense", "financial_expense", "Q5 |interest| <= |fin. expense|")):
        if sub in df and tot in df:
            m = df[[sub, tot]].dropna()
            viol = m[sub].abs() > m[tot].abs() * (1 + TOL)
            res.append({"check": label, "status": "tested", "n": len(m), "n_fail": int(viol.sum()),
                        "share_within_tol": 1 - viol.mean() if len(m) else np.nan})
        else:
            res.append({"check": label, "status": "not_testable", "n": 0})
    if "total_assets" in df and name.startswith("annual"):
        d = df.sort_values(["ticker", "fiscal_year"])
        r = np.log10(d["total_assets"].where(d["total_assets"] > 0) /
                     d.groupby("ticker")["total_assets"].shift(1).where(lambda s: s > 0))
        brk = d.loc[r.abs() >= 2, ["ticker", "fiscal_year", "total_assets"]]
        detail["scale_breaks"] = brk
        res.append({"check": "Q6 scale breaks (100x YoY in TA)", "status": "tested", "n": int(r.notna().sum()),
                    "n_fail": len(brk), "share_within_tol": 1 - len(brk) / max(1, r.notna().sum())})
        mag = d.groupby("fiscal_year")["total_assets"].median().reset_index(name="median_total_assets")
        detail["magnitude"] = mag
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in
           ("fiscal_year", "fiscal_quarter") and not c.endswith(("_q", "_ytd"))]
    detail["sign_profile"] = pd.DataFrame({
        "variable": num,
        "n_obs": [int(df[c].notna().sum()) for c in num],
        "share_negative": [float((df[c] < 0).mean()) if df[c].notna().any() else np.nan for c in num],
        "share_zero": [float((df[c] == 0).mean()) if df[c].notna().any() else np.nan for c in num]})
    for r_ in res:
        r_["table"] = name
    return res, detail


def missing_reports(master: pd.DataFrame | None):
    frames = []
    for f in PROCESSED.glob("value_status_*.parquet"):
        frames.append(pd.read_parquet(f).assign(dataset=f.stem.replace("value_status_", "")))
    if not frames:
        return {}
    vs = pd.concat(frames, ignore_index=True)
    out = {
        "by_variable": vs.pivot_table(index=["dataset", "canonical"], columns="value_status",
                                      values="ticker", aggfunc="count", fill_value=0).reset_index(),
        "by_year": vs.assign(miss=vs["value_status"] != "observed")
                     .groupby(["dataset", "fiscal_year"])["miss"].mean().reset_index(name="share_missing"),
        "by_firm": vs.assign(miss=vs["value_status"] != "observed")
                     .groupby(["dataset", "ticker"])["miss"].mean().reset_index(name="share_missing"),
    }
    if master is not None and "icb_level_1" in master:
        vi = vs.merge(master[["ticker", "icb_level_1"]], on="ticker", how="left")
        out["by_industry"] = vi.assign(miss=vi["value_status"] != "observed") \
            .groupby(["dataset", "icb_level_1"])["miss"].mean().reset_index(name="share_missing")
    return out


def main():
    rep = Report("Data Quality Report",
                 f"Interest deductibility project. Generated {now_utc()}. Checks are diagnostic; no value is altered.")
    all_res, any_table = [], False
    for t in TABLES:
        p = PROCESSED / f"{t}.parquet"
        if not p.exists():
            rep.h2(t)
            rep.note("Not produced: no confirmed-mapping data available for this table.")
            continue
        any_table = True
        df = pd.read_parquet(p)
        res, detail = run_table(t, df)
        all_res += res
        rep.h2(f"{t} ({len(df):,} observations, {df['ticker'].nunique():,} firms)")
        rep.table(pd.DataFrame(res).drop(columns="table"), "Identity and consistency checks (relative tolerance 0.5%).")
        if "magnitude" in detail:
            rep.table(detail["magnitude"], "Median total assets by year (provider-native unit; used to detect unit changes).")
        if len(detail.get("scale_breaks", [])):
            rep.table(detail["scale_breaks"], "Firm-years with a 100x change in total assets (possible unit break).")
        rep.table(detail["sign_profile"], "Sign profile of numeric variables.")
    master = pd.read_parquet(PROCESSED / "company_master.parquet") if (PROCESSED / "company_master.parquet").exists() else None
    miss = missing_reports(master)
    if miss:
        rep.h2("Missingness")
        rep.note("Status taxonomy: observed, null_in_row, field_absent, row_absent, permission_denied, "
                 "call_failed, unmapped. No missing value is replaced by zero.")
        rep.table(miss["by_variable"], "Cells by variable and status.")
        rep.table(miss["by_year"], "Share missing by year.")
        with pd.ExcelWriter(REPORTS / "missing_data_report.xlsx") as xw:
            for k, v in miss.items():
                v.to_excel(xw, sheet_name=k[:31], index=False)
    if not any_table:
        rep.p("No canonical financial tables exist yet. Run discovery, confirm the field mapping, "
              "fetch and normalise before validation.")
    if all_res:
        pd.DataFrame(all_res).to_csv(METADATA / "qa_results.csv", index=False)
    rep.save(REPORTS / "data_quality_report.html")
    log.info("data_quality_report.html written")


if __name__ == "__main__":
    main()
