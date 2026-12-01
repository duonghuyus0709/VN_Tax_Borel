"""Phase 6c: research-ready panels, Stata/R exports, DuckDB, dictionary, coverage.

Main panel = separate (legal-entity) statements, the unit on which CIT and the
interest cap are assessed. Consolidated panel is built identically and saved
separately for robustness. Exclusions are NOT applied to the saved panel; they
are encoded as flags (sample_main etc.) and every step is counted in
reports/sample_selection_report.csv.
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from src.common import DB_PATH, METADATA, PROCESSED, REPORTS, get_logger, load_yaml, now_utc
from src.construct_variables import COSTS, OUTFLOWS, construct

log = get_logger("build_panel")

DERIVED = {
    # name: (definition, formula, unit)
    "investment": ("Capital expenditure scaled by lagged assets", "capex_purchase_out / lag_total_assets", "ratio"),
    "net_investment": ("Capex net of disposal proceeds / lagged assets", "(capex_purchase_out - capex_disposal) / lag_total_assets", "ratio"),
    "interest_bearing_debt": ("Short- plus long-term borrowings incl. finance leases (VAS 320+338)", "short_term_borrowings + long_term_borrowings", "VND (provider unit)"),
    "leverage": ("Interest-bearing debt / total assets", "interest_bearing_debt / total_assets", "ratio"),
    "net_debt_issuance": ("Borrowing proceeds minus principal repaid / lagged assets", "(loan_issuance - loan_repayment_out) / lag_total_assets", "ratio"),
    "debt_growth": ("Change in interest-bearing debt / lagged assets", "d(interest_bearing_debt) / lag_total_assets", "ratio"),
    "cost_of_debt": ("Interest expense / average interest-bearing debt", "interest_expense_pos / mean(IBD_t, IBD_t-1)", "ratio"),
    "cash_holdings": ("Cash and equivalents / total assets", "cash_equivalents / total_assets", "ratio"),
    "cash_accumulation": ("Change in cash / lagged assets", "d(cash_equivalents) / lag_total_assets", "ratio"),
    "current_tax_burden": ("Current CIT expense / lagged assets", "current_tax_expense_pos / lag_total_assets", "ratio"),
    "cash_tax_burden": ("CIT paid / lagged assets", "cash_tax_paid_out / lag_total_assets", "ratio"),
    "current_etr": ("Current CIT / pretax profit; NA if pretax <= 0", "current_tax_expense_pos / pretax_profit", "ratio"),
    "cash_etr": ("CIT paid / pretax profit; NA if pretax <= 0", "cash_tax_paid_out / pretax_profit", "ratio"),
    "firm_size": ("Log total assets", "ln(total_assets)", "log VND"),
    "firm_age": ("Years since establishment", "fiscal_year - established_year", "years"),
    "sales_growth": ("Net revenue growth", "net_revenue / lag_net_revenue - 1", "ratio"),
    "roa": ("Net profit / average assets", "net_profit / mean(TA_t, TA_t-1)", "ratio"),
    "tangibility": ("Net tangible fixed assets / total assets", "tangible_fixed_assets / total_assets", "ratio"),
    "liquidity": ("Current ratio", "current_assets / current_liabilities", "ratio"),
    "capital_intensity": ("Tangible fixed assets / net revenue", "tangible_fixed_assets / net_revenue", "ratio"),
    "interest_coverage": ("EBIT / interest expense", "(pretax_profit + interest_expense_pos) / interest_expense_pos", "ratio"),
    "shares_outstanding_proxy": ("Contributed capital / 10,000 VND par; ignores treasury shares", "contributed_capital / 10000", "shares"),
    "market_cap": ("Unadjusted Dec close x shares proxy", "close_price_fye * shares_outstanding_proxy", "VND"),
    "market_to_book": ("Market cap / book equity", "market_cap / total_equity", "ratio"),
    "tobins_q_proxy": ("(Market cap + total liabilities) / total assets", "(market_cap + total_liabilities) / total_assets", "ratio"),
    "gross_interest": ("Interest expense (VAS IS code 23), positive", "interest_expense_pos", "VND"),
    "net_interest": ("Interest expense minus deposit and lending interest income (ND68/132)", "gross_interest - deposit_interest_income - lending_interest_income", "VND"),
    "net_interest_upper": ("Upper bound for net interest: no income deducted", "gross_interest", "VND"),
    "net_interest_lower": ("Lower bound: deducts CF code 27 (interest AND dividends received)", "gross_interest - cash_interest_received", "VND"),
    "ebitda_old_proxy": ("ND20 EBITDA proxy (accounting, not tax-return)", "operating_profit + gross_interest + depreciation_amortization", "VND"),
    "ebitda_new_proxy": ("ND68 EBITDA proxy", "operating_profit + net_interest + depreciation_amortization", "VND"),
    "nondeductible_old": ("Simulated non-deductible interest under 20% gross rule (regular cases only)", "max(0, gross_interest - 0.20*ebitda_old_proxy)", "VND"),
    "nondeductible_new": ("Simulated non-deductible interest under 30% net rule (regular cases only)", "max(0, net_interest - 0.30*ebitda_new_proxy)", "VND"),
    "relief_full": ("Simulated deduction relief from full 2020 change", "nondeductible_old - nondeductible_new", "VND"),
    "relief_cap_only": ("Simulated relief from 20%->30% cap only, gross base held fixed", "nondeductible_old - max(0, gross - 0.30*ebitda_old)", "VND"),
    "exposure_tightening_2017": ("Pre-2017 simulated non-deductible interest / TA (baseline 2016)", "nondeductible_old_2016 / total_assets_2016", "ratio"),
    "exposure_relaxation_2020": ("Simulated relief / TA, mean over 2017-2018 baseline", "mean_y(relief_full_y / total_assets_y), y in 2017-2018", "ratio"),
    "policy_scope_verified": ("In scope of ND20/132 per tax record (1/0); NA if not verified", "manual tax_related_party_flag, evidence=tax_record", "indicator"),
    "policy_scope_proxy": ("FS-note proxy: audited notes report related-party transactions; NA (not 0) otherwise. Consolidated filing is NOT used", "see build_panel.scope_flags", "indicator"),
    "has_consolidated_fs_2015_16": ("Descriptive: firm filed consolidated FS in 2015-16 (has subsidiaries). Not evidence of tax RP scope", "", "indicator"),
    "policy_scope_unknown": ("1 if neither verified nor proxy available", "", "indicator"),
    "post_2017": ("Fiscal year >= 2017 (ND20 first tax year)", "fiscal_year >= 2017", "indicator"),
    "post_2020": ("Fiscal year >= 2020 (ND68 enacted)", "fiscal_year >= 2020", "indicator"),
    "post_relax_taxyear": ("Fiscal year >= 2019 (ND68 retroactive first tax year)", "fiscal_year >= 2019", "indicator"),
    "event_time_2017": ("Event time relative to 2017", "fiscal_year - 2017", "years"),
    "event_time_2020": ("Event time relative to 2020", "fiscal_year - 2020", "years"),
}


def _read(name):
    p = PROCESSED / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def market_fye() -> pd.DataFrame:
    m = _read("market_monthly")
    if m.empty:
        return m
    m["fiscal_year"] = m["month"].str[:4].astype(int)
    dec = m[m["month"].str.endswith("-12")]
    return dec[["ticker", "fiscal_year", "close_price", "adjusted_close_price"]].rename(
        columns={"close_price": "close_price_fye", "adjusted_close_price": "adj_close_fye"})


def manual_wide(name: str) -> pd.DataFrame:
    d = _read(name)
    if d.empty:
        return d
    d = d[d["value_status"] == "collected"]
    d["fiscal_year"] = d["fiscal_year"].astype(int)
    w = d.pivot_table(index=["ticker", "fiscal_year", "statement_type"], columns="variable",
                      values="value", aggfunc="first").reset_index()
    ev = d.pivot_table(index=["ticker", "fiscal_year", "statement_type"], columns="variable",
                       values="evidence_class", aggfunc="first")
    ev.columns = [f"{c}__evidence" for c in ev.columns]
    return w.merge(ev.reset_index(), on=["ticker", "fiscal_year", "statement_type"], how="left")


def scope_flags(panel: pd.DataFrame, consolidated: pd.DataFrame) -> pd.DataFrame:
    """Policy-scope indicators.

    verified : tax_related_party_flag with evidence_class == tax_record (1/0), else NA
    proxy    : 1 only if audited FS notes report related-party transactions
               (related_party_transaction_flag == 1, evidence financial_statement);
               NA otherwise. Filing consolidated statements is NOT used as evidence
               of tax related-party scope; it is kept only as the descriptive
               `has_consolidated_fs_2015_16` indicator.
    unknown  : 1 if neither verified nor proxy is available.
    """
    p = panel
    cons_firms = set(consolidated.loc[consolidated["fiscal_year"].between(2015, 2016), "ticker"]) \
        if len(consolidated) else set()
    p["has_consolidated_fs_2015_16"] = p["ticker"].isin(cons_firms).astype(int)
    nan = pd.Series(np.nan, index=p.index)
    ver = pd.to_numeric(p["tax_related_party_flag"], errors="coerce") if "tax_related_party_flag" in p else nan
    ev_v = p["tax_related_party_flag__evidence"] if "tax_related_party_flag__evidence" in p else nan
    p["policy_scope_verified"] = ver.where(ev_v == "tax_record")
    acc = pd.to_numeric(p["related_party_transaction_flag"], errors="coerce") \
        if "related_party_transaction_flag" in p else nan
    ev_a = p["related_party_transaction_flag__evidence"] if "related_party_transaction_flag__evidence" in p else nan
    p["policy_scope_proxy"] = np.where((acc == 1) & (ev_a == "financial_statement"), 1.0, np.nan)
    p["policy_scope_proxy_basis"] = np.where(p["policy_scope_proxy"] == 1, "fs_note_rp_transactions", "")
    p["policy_scope_unknown"] = (p["policy_scope_verified"].isna() & pd.isna(p["policy_scope_proxy"])).astype(int)
    return p


def build_annual(stype: str, master: pd.DataFrame, consolidated: pd.DataFrame, fin_l1: list[str]):
    df = _read(f"annual_financial_{stype}")
    if df.empty:
        return None
    mkt = market_fye()
    panel, exposures, conv = construct(df, mkt if len(mkt) else None)
    (METADATA / f"sign_conventions_{stype}.json").write_text(json.dumps(conv, indent=2), encoding="utf-8")
    panel = panel.merge(exposures, on="ticker", how="left")
    if len(master):
        cols = [c for c in ["ticker", "firm_id", "company_name", "exchange", "icb_code", "icb_level_1",
                            "icb_level_2", "icb_level_3", "icb_level_4", "established_date", "source_lists"] if c in master]
        panel = panel.merge(master[cols].drop_duplicates("ticker"), on="ticker", how="left")
    if "firm_id" not in panel:
        panel["firm_id"] = "TICKER_" + panel["ticker"]
    panel["firm_id"] = panel["firm_id"].fillna("TICKER_" + panel["ticker"])
    lvl = "icb_level_2" if "icb_level_2" in panel else None
    panel["industry_id"] = pd.factorize(panel[lvl])[0] + 1 if lvl else np.nan
    panel.loc[panel[lvl].isna() if lvl else panel.index, "industry_id"] = np.nan
    panel["financial_firm"] = panel["icb_level_1"].isin(fin_l1).astype(int) if "icb_level_1" in panel else np.nan
    est = pd.to_datetime(panel.get("established_date"), errors="coerce") if "established_date" in panel else None
    panel["firm_age"] = panel["fiscal_year"] - est.dt.year if est is not None else np.nan
    rp = manual_wide("related_party_transactions")
    if len(rp):
        panel = panel.merge(rp[rp["statement_type"] == stype].drop(columns="statement_type"),
                            on=["ticker", "fiscal_year"], how="left")
    own = manual_wide("ownership_history")
    if len(own):
        panel = panel.merge(own.drop(columns="statement_type"), on=["ticker", "fiscal_year"], how="left")
    for c in ("state_ownership", "foreign_ownership"):
        if c not in panel:
            panel[c] = np.nan   # not available from SDK; manual collection pending
    panel = scope_flags(panel.copy(), consolidated)
    panel["fiscal_quarter"] = pd.NA
    panel["post_2017"] = (panel["fiscal_year"] >= 2017).astype(int)
    panel["post_2020"] = (panel["fiscal_year"] >= 2020).astype(int)
    panel["post_relax_taxyear"] = (panel["fiscal_year"] >= 2019).astype(int)
    panel["event_time_2017"] = panel["fiscal_year"] - 2017
    panel["event_time_2020"] = panel["fiscal_year"] - 2020
    panel["fye_assumed_december"] = 1
    return panel


def selection_report(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    steps = []
    def add(label, firms, obs, rule):
        steps.append({"step": len(steps) + 1, "description": label, "rule": rule, "n_firms": firms, "n_firm_years": obs})
    add("Universe (current lists + supplementary)", universe["ticker"].nunique() if len(universe) else np.nan, np.nan, "fetch_universe")
    add("Firms with any separate annual statement", panel["ticker"].nunique(), len(panel), "annual_financial_separate")
    nf = panel[panel["financial_firm"] != 1]
    add("Non-financial firms", nf["ticker"].nunique(), len(nf), "icb_level_1 not in financial list")
    pre = nf[nf["ticker"].isin(nf.loc[nf["fiscal_year"] == 2016, "ticker"])]
    add("With FY2016 baseline row", pre["ticker"].nunique(), len(pre), "fiscal_year 2016 present")
    e17 = pre[pre["exposure_tightening_2017"].notna()]
    add("2017 exposure defined (regular case)", e17["ticker"].nunique(), len(e17), "exposure_case_2016 == regular")
    e20 = nf[nf["exposure_relaxation_2020"].notna()]
    add("2020 exposure defined (net interest observed)", e20["ticker"].nunique(), len(e20), "deposit+lending interest observed 2017-18")
    e20b = nf[nf["exposure_relaxation_2020_upper"].notna()]
    add("2020 exposure bounds defined", e20b["ticker"].nunique(), len(e20b), "bounds via CF code 27")
    sc = nf[nf["policy_scope_unknown"] == 0]
    add("Policy scope verified or proxied", sc["ticker"].nunique(), len(sc), "policy_scope_unknown == 0")
    return pd.DataFrame(steps)


def winsorized(panel: pd.DataFrame, cols: list[str], cfg: dict) -> pd.DataFrame:
    w = panel.copy()
    lo, hi = cfg["lower"], cfg["upper"]
    for c in cols:
        if c not in w:
            continue
        if cfg.get("by_year"):
            q = w.groupby("fiscal_year")[c].transform(lambda s: s.quantile(lo)), \
                w.groupby("fiscal_year")[c].transform(lambda s: s.quantile(hi))
        else:
            q = w[c].quantile(lo), w[c].quantile(hi)
        w[f"{c}_w"] = w[c].clip(q[0], q[1])
    return w


def stata_export(df: pd.DataFrame, path) -> dict:
    d = df.copy()
    rename, used = {}, set()
    for c in d.columns:
        n = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in c)[:32]
        base, k = n, 1
        while n in used:
            n = f"{base[:29]}_{k}"; k += 1
        used.add(n); rename[c] = n
    d = d.rename(columns=rename)
    for c in d.columns:
        if d[c].dtype == bool or str(d[c].dtype) == "boolean":
            d[c] = d[c].astype("float").astype("Int8")
        elif str(d[c].dtype).startswith(("Int", "Float")):
            d[c] = d[c].astype("float64")
        elif d[c].isna().all():
            d[c] = pd.Series(np.nan, index=d.index, dtype="float64")
        elif d[c].dtype == object or str(d[c].dtype).startswith("string"):
            num = pd.to_numeric(d[c], errors="coerce")
            if num.notna().sum() == d[c].notna().sum():
                d[c] = num.astype("float64")
                continue
            d[c] = d[c].astype(str).replace({"nan": "", "None": "", "<NA>": ""}).str.slice(0, 2000)
        elif "datetime" in str(d[c].dtype):
            d[c] = d[c].dt.tz_localize(None) if getattr(d[c].dt, "tz", None) else d[c]
    for c in d.columns:
        if str(d[c].dtype) == "Int8":
            d[c] = d[c].astype("float64")
    d.to_stata(path, write_index=False, version=118)
    return {v: k for k, v in rename.items() if k != v}


def main():
    rc = load_yaml("research_config.yaml")
    master = _read("company_master")
    universe = _read("universe")
    consolidated = _read("annual_financial_consolidated")
    fin = rc["sample"]["financial_icb_level1"]
    outputs = {}
    for stype in ("separate", "consolidated"):
        panel = build_annual(stype, master, consolidated, fin)
        if panel is None:
            log.warning("annual %s: no data", stype)
            continue
        panel["sample_main"] = ((panel["financial_firm"] != 1) & panel["fiscal_year"].between(*rc["study"]["annual_years"])).astype(int)
        outputs[stype] = panel
    if "separate" not in outputs:
        log.error("no separate annual panel; nothing exported")
        return
    panel = outputs["separate"]
    tax_cols = [c for c in panel.columns if c.startswith(("gross_interest", "net_interest", "ebitda_", "nondeductible_",
                                                          "relief_", "exposure_", "flag_", "interest_to_ebitda",
                                                          "current_year_nondeductible", "actual_nondeductible",
                                                          "interest_carryforward", "retroactive_", "actual_tax_",
                                                          "tax_scope", "tax_disclosure", "cyni_", "statutory_rate",
                                                          "check_tax_effect"))]
    panel["predicted_nondeductible_interest"] = np.where(
        panel["fiscal_year"].between(2017, 2018), panel["nondeductible_old"],
        np.where(panel["fiscal_year"] >= 2019, panel["nondeductible_new"], np.nan))
    tax_cols.append("predicted_nondeductible_interest")
    panel[["firm_id", "ticker", "fiscal_year", "statement_type"] + tax_cols].to_parquet(
        PROCESSED / "tax_specific_variables.parquet", index=False)
    panel.to_parquet(PROCESSED / "research_panel_annual.parquet", index=False)
    panel.to_csv(PROCESSED / "research_panel_annual.csv", index=False)
    rename = stata_export(panel, PROCESSED / "research_panel_annual.dta")
    (METADATA / "stata_name_map.json").write_text(json.dumps(rename, indent=2), encoding="utf-8")
    if "consolidated" in outputs:
        outputs["consolidated"].to_parquet(PROCESSED / "research_panel_annual_consolidated.parquet", index=False)
    outcomes = ["investment", "net_investment", "leverage", "net_debt_issuance", "debt_growth", "cost_of_debt",
                "cash_holdings", "cash_accumulation", "current_tax_burden", "cash_tax_burden", "current_etr",
                "cash_etr", "roa", "sales_growth", "tobins_q_proxy", "market_to_book", "interest_coverage"]
    if rc["winsorization"]["enabled"]:
        winsorized(panel, outcomes, rc["winsorization"]).to_parquet(PROCESSED / "research_panel_annual_winsorized.parquet", index=False)
    sel = selection_report(panel, universe)
    sel.to_csv(REPORTS / "sample_selection_report.csv", index=False)
    build_quarterly()
    write_dictionary(panel)
    load_duckdb()
    log.info("panel: %d firm-years, %d firms", len(panel), panel["ticker"].nunique())


def build_quarterly():
    q = _read("quarterly_financial_separate")
    if q.empty:
        return
    q = q.sort_values(["ticker", "fiscal_year", "fiscal_quarter"]).copy()
    q["t"] = q["fiscal_year"] * 4 + q["fiscal_quarter"].astype(float)
    g = q.groupby("ticker")
    cons = g["t"].shift(1) == q["t"] - 1
    q["lag_total_assets"] = g["total_assets"].shift(1).where(cons) if "total_assets" in q else np.nan
    def sd(a, b):
        return (a / b.where(b > 0)).astype(float)
    if "capex_purchase_q" in q:
        neg = (q["capex_purchase_q"].dropna() < 0).mean() > 0.9
        q["capex_q_out"] = -q["capex_purchase_q"] if neg else q["capex_purchase_q"]
        q["investment"] = sd(q["capex_q_out"], q["lag_total_assets"])
    for c, num, den in (("leverage", None, "total_assets"), ("cash_holdings", "cash_equivalents", "total_assets")):
        if c == "leverage" and {"short_term_borrowings", "long_term_borrowings", "total_assets"} <= set(q):
            q["leverage"] = sd(q["short_term_borrowings"] + q["long_term_borrowings"], q["total_assets"])
        elif num and {num, den} <= set(q):
            q[c] = sd(q[num], q[den])
    q["event_time_2017"] = q["fiscal_year"] - 2017
    q["event_time_2020"] = q["fiscal_year"] - 2020
    q.to_parquet(PROCESSED / "research_panel_quarterly.parquet", index=False)
    stata_export(q, PROCESSED / "research_panel_quarterly.dta")


def write_dictionary(panel: pd.DataFrame):
    mp = METADATA / "financial_item_mapping.csv"
    m = pd.read_csv(mp, dtype=str) if mp.exists() else pd.DataFrame()
    conf = m[m["status"] == "confirmed"].set_index("canonical") if len(m) else pd.DataFrame()
    rows = []
    for c in panel.columns:
        cov = float(panel[c].notna().mean())
        if c in DERIVED:
            d, f, u = DERIVED[c]
            rows.append({"variable": c, "definition": d, "formula": f, "unit": u, "source": "derived",
                         "api_field": "", "frequency": "annual", "statement_type": "separate (main)",
                         "coverage": cov, "missing_rule": "NA when any input NA or denominator <= 0; never set to 0",
                         "measurement_limits": ""})
        elif len(conf) and c in conf.index:
            r = conf.loc[c]
            rows.append({"variable": c, "definition": c, "formula": "", "unit": "provider-native (VND, verify)",
                         "source": "FiinQuantX get_financial_statement", "api_field": r["api_path"],
                         "frequency": "annual", "statement_type": "separate (main)", "coverage": cov,
                         "missing_rule": "value_status taxonomy (validate_data)", "measurement_limits": r.get("note", "")})
        else:
            rows.append({"variable": c, "definition": "", "formula": "", "unit": "", "source": "pipeline",
                         "api_field": "", "frequency": "annual", "statement_type": "", "coverage": cov,
                         "missing_rule": "", "measurement_limits": ""})
    with pd.ExcelWriter(REPORTS / "data_dictionary.xlsx") as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="dictionary", index=False)
        if len(m):
            m.to_excel(xw, sheet_name="item_mapping", index=False)


def load_duckdb():
    DB_PATH.parent.mkdir(exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    for f in sorted(PROCESSED.glob("*.parquet")):
        con.execute(f'CREATE OR REPLACE TABLE "{f.stem}" AS SELECT * FROM read_parquet(?)', [str(f)])
    mf = METADATA / "call_manifest.jsonl"
    if mf.exists():
        con.execute("CREATE OR REPLACE TABLE call_manifest AS SELECT * FROM read_json_auto(?)", [str(mf)])
    con.execute("CREATE OR REPLACE TABLE build_info AS SELECT ? AS built_at", [now_utc()])
    con.close()


if __name__ == "__main__":
    main()
