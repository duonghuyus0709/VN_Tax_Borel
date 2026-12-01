"""Phase 6b: research variables from canonical line items (one statement type at a time).

Design rules
  * Inputs are never overwritten; every derived column is new.
  * Lags require the immediately preceding fiscal year for the same firm.
  * Ratios with a non-positive or missing denominator are NA (never 0 / inf).
  * Outflow sign convention is inferred from the data (share of negative values)
    and recorded; individual values with the opposite sign are flagged, not flipped.
  * Tax-EBITDA and policy exposure follow ND20/2017 and ND68/2020 (ND132/2020)
    definitions as configured in research_config.yaml; special cases are flagged
    and excluded from the main exposure rather than handled mechanically.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.common import METADATA, get_logger, load_yaml

log = get_logger("construct_variables")
OUTFLOWS = ["capex_purchase", "interest_paid", "cash_tax_paid", "loan_repayment",
            "lease_repayment", "dividends_paid"]
COSTS = ["interest_expense", "current_tax_expense", "deferred_tax_expense", "cogs",
         "financial_expense", "selling_expense", "administrative_expense"]
PAR_VALUE_VND = 10_000  # statutory par value of listed VN shares (Law on Securities)


def _col(df, c):
    return df[c] if c in df else pd.Series(np.nan, index=df.index, dtype="float64")


def safe_div(num, den, positive_den=True):
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    bad = den.isna() | (den <= 0 if positive_den else den == 0)
    return (num / den.where(~bad)).astype("float64")


def infer_outflow_conventions(df: pd.DataFrame) -> dict:
    conv = {}
    for v in OUTFLOWS + COSTS:
        s = _col(df, v).dropna()
        s = s[s != 0]
        if len(s) < 20:
            conv[v] = {"convention": "undetermined", "n": int(len(s))}
            continue
        neg = float((s < 0).mean())
        conv[v] = {"n": int(len(s)), "share_negative": round(neg, 4),
                   "convention": "negative" if neg >= 0.9 else "positive" if neg <= 0.1 else "mixed"}
    return conv


def outflow_positive(df, v, conv) -> tuple[pd.Series, pd.Series]:
    """Return (magnitude of outflow >= 0, anomaly flag)."""
    x = _col(df, v)
    c = conv.get(v, {}).get("convention", "undetermined")
    if c == "negative":
        return (-x).where(x <= 0), (x > 0)
    if c == "positive":
        return x.where(x >= 0), (x < 0)
    return pd.Series(np.nan, index=df.index), x.notna()  # cannot decide: NA + flag


def cost_positive(df, v, conv) -> pd.Series:
    """Cost expressed as a positive expense. The provider-wide sign convention is
    applied uniformly, so a genuine negative cost (e.g. a tax benefit) stays negative."""
    x = _col(df, v)
    c = conv.get(v, {}).get("convention", "undetermined")
    if c == "negative":
        return -x
    if c == "positive":
        return x
    return pd.Series(np.nan, index=df.index)


def add_lags(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.sort_values(["ticker", "fiscal_year"]).copy()
    g = df.groupby("ticker")
    consecutive = g["fiscal_year"].shift(1) == df["fiscal_year"] - 1
    for c in cols:
        if c in df:
            df[f"lag_{c}"] = g[c].shift(1).where(consecutive)
    return df


def tax_ebitda(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    op = _col(df, "operating_profit")
    gross = df["interest_expense_pos"]
    da = _col(df, "depreciation_amortization")
    dep_inc = _col(df, "deposit_interest_income")
    lend_inc = _col(df, "lending_interest_income")
    df["gross_interest"] = gross
    # ND68/ND132 deduct deposit AND lending interest. Many issuers print one combined
    # note line ("Lãi tiền gửi và cho vay"); it is used only when the two separate
    # lines are not both observed. NA otherwise (never zero-filled).
    combined = _col(df, "deposit_lending_interest_income_combined")
    sep_ok = dep_inc.notna() & lend_inc.notna()
    df["net_interest"] = np.where(sep_ok, gross - dep_inc - lend_inc, gross - combined)
    df["net_interest_basis"] = np.select([sep_ok, combined.notna()], ["separate_lines", "combined_line"], "unobserved")
    # Bounds when deposit/lending interest are not separately reported:
    #   upper bound: no deduction (= gross interest)
    #   lower bound: deduct cash interest+dividends received (CF code 27), which
    #                over-deducts (includes dividends) -> labelled bound, not estimate
    cir = _col(df, "cash_interest_received")
    df["net_interest_upper"] = gross
    df["net_interest_lower"] = gross - cir.abs()
    # D&A from the indirect cash-flow add-back only; IS depreciation/amortisation
    # items are NOT added again (double-counting guard).
    df["ebitda_old_proxy"] = op + gross + da
    df["ebitda_new_proxy"] = op + df["net_interest"] + da
    df["ebitda_new_proxy_upper"] = op + df["net_interest_upper"] + da
    df["ebitda_new_proxy_lower"] = op + df["net_interest_lower"] + da
    df["flag_da_missing"] = da.isna()                   # e.g. direct-method cash flow
    df["flag_ebitda_old_nonpos"] = df["ebitda_old_proxy"] <= 0
    df["flag_net_interest_nonpos"] = df["net_interest"] <= 0
    df["flag_net_interest_unobserved"] = df["net_interest"].isna() & gross.notna()
    df["interest_to_ebitda_old"] = safe_div(gross, df["ebitda_old_proxy"])
    return df


def _nondeductible(interest, ebitda, cap):
    return np.maximum(0.0, interest - cap * ebitda)


def exposure_components(df: pd.DataFrame, pol: dict) -> pd.DataFrame:
    c_old, c_new = pol["nd20_2017"]["cap_pct"], pol["nd68_2020"]["cap_pct"]
    gi, eo = df["gross_interest"], df["ebitda_old_proxy"]
    ta = _col(df, "total_assets")
    regular_old = gi.notna() & eo.notna() & (eo > 0)
    df["nondeductible_old"] = _nondeductible(gi, eo, c_old).where(regular_old)
    # cap-only counterfactual: same gross base, 30% cap
    df["nondeductible_cap30_grossbase"] = _nondeductible(gi, eo, c_new).where(regular_old)
    for tag, ni, en in (("", "net_interest", "ebitda_new_proxy"),
                        ("_upper", "net_interest_upper", "ebitda_new_proxy_upper"),
                        ("_lower", "net_interest_lower", "ebitda_new_proxy_lower")):
        n, e = df[ni], df[en]
        reg = n.notna() & e.notna() & (e > 0)
        nd = pd.Series(np.where(n <= 0, 0.0, _nondeductible(n, e, c_new)), index=df.index).where(reg)
        df[f"nondeductible_new{tag}"] = nd
        df[f"relief_full{tag}"] = df["nondeductible_old"] - nd
    df["relief_cap_only"] = df["nondeductible_old"] - df["nondeductible_cap30_grossbase"]
    df["exposure_case"] = np.select(
        [gi.isna() | eo.isna(), eo <= 0, df["net_interest"].isna(), df["net_interest"] <= 0],
        ["missing_component", "ebitda_nonpositive", "net_interest_unobserved", "net_interest_nonpositive"],
        default="regular")
    # scaled by same-year total assets (the baseline-year scaling is done in build_exposures)
    df["_ta"] = ta
    return df


def build_exposures(df: pd.DataFrame, rc: dict) -> pd.DataFrame:
    """Firm-level predetermined exposures from baseline windows (one row per firm)."""
    ex = rc["exposure"]
    out = pd.DataFrame({"ticker": sorted(df["ticker"].unique())}).set_index("ticker")

    def window(years, num_col, label):
        w = df[df["fiscal_year"].isin(years)].copy()
        w["r"] = safe_div(w[num_col], w["_ta"])
        g = w.groupby("ticker")
        val = g["r"].mean()
        n = g["r"].count()
        val = val.where(n == len(years))  # require every baseline year
        out[label] = val
        out[f"{label}__nyears"] = n

    for i, yrs in enumerate([ex["tightening_2017_baselines"]["main"]] + ex["tightening_2017_baselines"]["sensitivity"]):
        assert max(yrs) < 2017, "2017 exposure must be pre-2017"
        tag = "" if i == 0 else f"_b{'_'.join(map(str, yrs))}"
        window(yrs, "nondeductible_old", f"exposure_tightening_2017{tag}")
    for i, yrs in enumerate([ex["relaxation_2020_baselines"]["main"]] + ex["relaxation_2020_baselines"]["sensitivity"]):
        tag = "" if i == 0 else f"_b{'_'.join(map(str, yrs))}"
        window(yrs, "relief_full", f"exposure_relaxation_2020{tag}")
        window(yrs, "relief_full_upper", f"exposure_relaxation_2020_upper{tag}")
        window(yrs, "relief_full_lower", f"exposure_relaxation_2020_lower{tag}")
        window(yrs, "relief_cap_only", f"exposure_relax_caponly_2020{tag}")
    # baseline cases and interest/EBITDA (descriptive)
    b16 = df[df["fiscal_year"] == 2016].set_index("ticker")
    out["exposure_case_2016"] = b16["exposure_case"]
    out["interest_to_ebitda_2016"] = b16["interest_to_ebitda_old"]
    b18 = df[df["fiscal_year"].isin([2017, 2018])].groupby("ticker")["interest_to_ebitda_old"].mean()
    out["interest_to_ebitda_2017_2018"] = b18
    # standardised versions (z-score across firms with defined exposure); raw kept
    for c in [c for c in out.columns if c.startswith("exposure_") and "__" not in c and "case" not in c]:
        s = out[c]
        out[f"{c}_std"] = (s - s.mean()) / s.std(ddof=0) if s.notna().sum() > 1 else np.nan
    return out.reset_index()


def construct(df: pd.DataFrame, market_fye: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rc = load_yaml("research_config.yaml")
    df = df.copy()
    conv = infer_outflow_conventions(df)
    for v in COSTS:
        df[f"{v}_pos"] = cost_positive(df, v, conv)
    for v in OUTFLOWS:
        df[f"{v}_out"], df[f"flag_sign_{v}"] = outflow_positive(df, v, conv)
    df["interest_bearing_debt"] = _col(df, "short_term_borrowings") + _col(df, "long_term_borrowings")
    df = add_lags(df, ["total_assets", "interest_bearing_debt", "cash_equivalents", "net_revenue",
                       "tangible_fixed_assets", "tangible_assets_gross", "construction_in_progress",
                       "intangible_fixed_assets"])
    lta = df["lag_total_assets"]
    capex = df["capex_purchase_out"]
    disp = _col(df, "capex_disposal").clip(lower=0)
    df["investment"] = safe_div(capex, lta)
    df["net_investment"] = safe_div(capex - disp, lta)
    df["capex_source"] = np.where(capex.notna(), "cash_flow_code21", "missing")
    # Balance-sheet based alternatives (sensitivity only; NA whenever an input is missing):
    #  (1) net tangible PP&E change + depreciation  ~ gross investment in tangible assets
    #  (2) change in gross tangible cost + change in construction in progress
    da = _col(df, "depreciation_amortization")
    df["investment_alt_ppe_da"] = safe_div(_col(df, "tangible_fixed_assets") - df["lag_tangible_fixed_assets"] + da, lta)
    df["investment_alt_gross_cip"] = safe_div(
        (_col(df, "tangible_assets_gross") - df["lag_tangible_assets_gross"])
        + (_col(df, "construction_in_progress") - df["lag_construction_in_progress"]), lta)
    df["investment_alt_gross_only"] = safe_div(_col(df, "tangible_assets_gross") - df["lag_tangible_assets_gross"], lta)
    df["leverage"] = safe_div(df["interest_bearing_debt"], _col(df, "total_assets"))
    df["net_debt_issuance"] = safe_div(_col(df, "loan_issuance") - df["loan_repayment_out"], lta)
    df["debt_growth"] = safe_div(df["interest_bearing_debt"] - df["lag_interest_bearing_debt"], lta)
    avg_debt = (df["interest_bearing_debt"] + df["lag_interest_bearing_debt"]) / 2
    df["cost_of_debt"] = safe_div(df["interest_expense_pos"], avg_debt)
    df["cash_holdings"] = safe_div(_col(df, "cash_equivalents"), _col(df, "total_assets"))
    df["cash_accumulation"] = safe_div(_col(df, "cash_equivalents") - df["lag_cash_equivalents"], lta)
    cte = df["current_tax_expense_pos"]
    df["current_tax_burden"] = safe_div(cte, lta)
    df["cash_tax_burden"] = safe_div(df["cash_tax_paid_out"], lta)
    ptp = _col(df, "pretax_profit")
    df["current_etr"] = safe_div(cte, ptp)          # NA when pretax profit <= 0
    df["cash_etr"] = safe_div(df["cash_tax_paid_out"], ptp)
    df["flag_etr_outside_0_1"] = (df["current_etr"] < 0) | (df["current_etr"] > 1)
    # controls
    df["firm_size"] = np.log(_col(df, "total_assets").where(_col(df, "total_assets") > 0))
    df["sales_growth"] = safe_div(_col(df, "net_revenue"), df["lag_net_revenue"]) - 1
    df["roa"] = safe_div(_col(df, "net_profit"), (_col(df, "total_assets") + lta) / 2)
    df["tangibility"] = safe_div(_col(df, "tangible_fixed_assets"), _col(df, "total_assets"))
    df["liquidity"] = safe_div(_col(df, "current_assets"), _col(df, "current_liabilities"))
    df["capital_intensity"] = safe_div(_col(df, "tangible_fixed_assets"), _col(df, "net_revenue"))
    df["ebit"] = ptp + df["interest_expense_pos"]
    df["interest_coverage"] = safe_div(df["ebit"], df["interest_expense_pos"])
    if market_fye is not None and len(market_fye):
        df = df.merge(market_fye, on=["ticker", "fiscal_year"], how="left")
        df["shares_outstanding_proxy"] = _col(df, "contributed_capital") / PAR_VALUE_VND
        df["market_cap"] = df["close_price_fye"] * df["shares_outstanding_proxy"]
        df["market_to_book"] = safe_div(df["market_cap"], _col(df, "total_equity"))
        df["tobins_q_proxy"] = safe_div(df["market_cap"] + _col(df, "total_liabilities"), _col(df, "total_assets"))
    df = tax_ebitda(df, rc)
    df = exposure_components(df, rc["policy"])
    exposures = build_exposures(df, rc)
    return df, exposures, conv
