"""Unit tests on hand-built toy inputs. These fixtures exist only to test the
arithmetic; they are never written to data/ and are not research data."""
import numpy as np
import pandas as pd
import pytest

from src.construct_variables import (_nondeductible, add_lags, cost_positive, exposure_components,
                                     infer_outflow_conventions, outflow_positive, safe_div, tax_ebitda)
from src.fs_parse import split_record, to_long
from src.normalize_data import add_standalone_quarters

POL = {"nd20_2017": {"cap_pct": 0.20}, "nd68_2020": {"cap_pct": 0.30}}


def test_safe_div_nonpositive_denominator_is_na():
    r = safe_div(pd.Series([1.0, 1.0, 1.0]), pd.Series([2.0, 0.0, -1.0]))
    assert r.iloc[0] == 0.5 and r.iloc[1:].isna().all()


def test_lag_requires_consecutive_year():
    df = pd.DataFrame({"ticker": ["A"] * 3, "fiscal_year": [2015, 2016, 2018], "total_assets": [1., 2., 3.]})
    out = add_lags(df, ["total_assets"])
    assert np.isnan(out["lag_total_assets"].iloc[0])
    assert out["lag_total_assets"].iloc[1] == 1.0
    assert np.isnan(out["lag_total_assets"].iloc[2])  # 2017 missing -> no lag


def test_outflow_convention_inferred_and_anomaly_flagged():
    df = pd.DataFrame({"capex_purchase": [-10.0] * 25 + [5.0]})
    conv = infer_outflow_conventions(df)
    assert conv["capex_purchase"]["convention"] == "negative"
    mag, flag = outflow_positive(df, "capex_purchase", conv)
    assert mag.iloc[0] == 10 and np.isnan(mag.iloc[-1]) and flag.iloc[-1]


def test_cost_sign_keeps_genuine_negative_cost():
    df = pd.DataFrame({"current_tax_expense": [-10.0] * 25 + [3.0]})  # last = tax benefit
    conv = infer_outflow_conventions(df)
    pos = cost_positive(df, "current_tax_expense", conv)
    assert pos.iloc[0] == 10 and pos.iloc[-1] == -3


def test_nondeductible_formula():
    assert _nondeductible(np.array([50.0]), np.array([100.0]), 0.2)[0] == 30.0
    assert _nondeductible(np.array([10.0]), np.array([100.0]), 0.2)[0] == 0.0


def _toy():
    return pd.DataFrame({
        "ticker": ["A", "B", "C"], "fiscal_year": [2016] * 3,
        "operating_profit": [60.0, -200.0, 60.0], "interest_expense_pos": [40.0, 40.0, 40.0],
        "depreciation_amortization": [20.0, 20.0, np.nan],
        "deposit_interest_income": [5.0, 5.0, np.nan], "lending_interest_income": [5.0, 5.0, np.nan],
        "cash_interest_received": [12.0, 12.0, 12.0], "total_assets": [1000.0] * 3})


def test_tax_ebitda_and_exposure_cases():
    df = exposure_components(tax_ebitda(_toy(), {}), POL)
    a = df.iloc[0]
    assert a["ebitda_old_proxy"] == 120.0                     # 60 + 40 + 20
    assert a["net_interest"] == 30.0 and a["ebitda_new_proxy"] == 110.0
    assert a["nondeductible_old"] == pytest.approx(40 - 24)    # 16
    assert a["nondeductible_new"] == 0.0                       # 30 - 33 < 0
    assert a["relief_full"] == pytest.approx(16.0)
    assert a["relief_cap_only"] == pytest.approx(16 - 4)       # gross 40 - 0.3*120 = 4
    assert a["exposure_case"] == "regular"
    assert df.iloc[1]["exposure_case"] == "ebitda_nonpositive" and np.isnan(df.iloc[1]["nondeductible_old"])
    assert df.iloc[2]["exposure_case"] == "missing_component"  # D&A missing


def test_ytd_differencing_only_for_flows():
    q = pd.DataFrame({"ticker": ["A"] * 4, "statement_type": ["separate"] * 4, "fiscal_year": [2018] * 4,
                      "fiscal_quarter": [1, 2, 3, 4], "net_revenue": [10., 25., 45., 70.],
                      "total_assets": [100., 110., 120., 130.]})
    out = add_standalone_quarters(q, ["net_revenue"], "ytd")
    assert out["net_revenue_q"].tolist() == [10, 15, 20, 25]
    assert "total_assets_q" not in out


def test_ytd_gap_quarter_not_differenced():
    q = pd.DataFrame({"ticker": ["A"] * 3, "statement_type": ["separate"] * 3, "fiscal_year": [2018] * 3,
                      "fiscal_quarter": [1, 3, 4], "net_revenue": [10., 45., 70.]})
    out = add_standalone_quarters(q, ["net_revenue"], "ytd")
    assert np.isnan(out["net_revenue_q"].iloc[1]) and out["net_revenue_q"].iloc[2] == 25


def test_fs_parse_meta_vs_items():
    rec = {"ticker": "AAA", "year": 2016, "quarter": None,
           "incomestatement": {"net_sales": 100.0, "costs": {"cogs": -60.0}, "note": None}}
    meta, items = split_record(rec)
    assert set(meta) == {"ticker", "year", "quarter"}
    assert items["incomestatement.costs.cogs"] == -60.0
    long = to_long([rec], {"dataset": "t"})
    assert set(long["field_path"]) == {"incomestatement.net_sales", "incomestatement.costs.cogs", "incomestatement.note"}
    assert long.loc[long["field_path"] == "incomestatement.note", "is_null"].iloc[0]
