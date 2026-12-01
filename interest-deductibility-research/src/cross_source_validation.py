"""Cross-source validation: PDF-extracted consolidated values vs the CC BY 4.0
VN500 dataset (data.thebulltrust.com; upstream vnstock/VCI; consolidated).

Neither source is treated as ground truth. Both values are stored. Only
consolidated-vs-consolidated comparisons are made; separate statements are
reported as not comparable. Output: reports/cross_source_validation.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import PROCESSED, REPORTS, get_logger
from src.providers.thebulltrust_provider import TheBullTrustProvider

log = get_logger("cross_source_validation")

# exact labels observed in the VN500 workbook -> canonical
LABELS = {
    "Doanh thu thuần": "net_revenue", "Giá vốn hàng bán": "cogs", "Lợi nhuận gộp": "gross_profit",
    "Doanh thu hoạt động tài chính": "financial_income", "Chi phí tài chính": "financial_expense",
    "Chi phí lãi vay": "interest_expense", "Lãi/(lỗ) trước thuế": "pretax_profit",
    "Thuế thu nhập doanh nghiệp - hiện thời": "current_tax_expense",
    "Lãi/(lỗ) thuần sau thuế": "net_profit", "Lãi/(lỗ) từ hoạt động kinh doanh": "operating_profit",
    "Khấu hao TSCĐ và BĐSĐT": "depreciation_amortization",
    "Tiền chi để mua sắm, xây dựng TSCĐ và các tài sản dài hạn khác": "capex_purchase",
    "Thuế thu nhập doanh nghiệp đã nộp": "cash_tax_paid", "Tiền lãi vay đã trả": "interest_paid",
    "Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh": "operating_cash_flow",
    "Tiền và tương đương tiền": "cash_equivalents",
}


def diagnose(a, b) -> str:
    if pd.isna(a) or pd.isna(b):
        return "missing_in_one_source"
    if abs(a - b) <= max(2, 1e-6 * abs(a)):
        return "match"
    if abs(abs(a) - abs(b)) <= max(2, 1e-6 * abs(a)):
        return "sign_convention"
    for f in (1e3, 1e6, 1e9):
        if b and abs(a / b - f) < 1e-3 or a and abs(b / a - f) < 1e-3:
            return f"unit_factor_{int(f)}"
    return "value_difference"


def main():
    tb = TheBullTrustProvider().statements_long()
    tb = tb[tb["original_item_label"].isin(LABELS)].copy()
    tb["canonical"] = tb["original_item_label"].map(LABELS)
    tb = tb.drop_duplicates(["ticker", "fiscal_year", "canonical"])
    sel = pd.read_parquet(PROCESSED / "value_provenance_annual.parquet")
    rows = []
    for st in ("consolidated", "separate"):
        s = sel[sel["statement_type"] == st][["ticker", "fiscal_year", "canonical", "value_final",
                                               "verification_status", "source_reference"]]
        j = s.merge(tb[["ticker", "fiscal_year", "canonical", "value", "original_item_label"]],
                    on=["ticker", "fiscal_year", "canonical"], how="inner")
        j["statement_type_pdf"] = st
        j["comparison"] = [diagnose(a, b) if st == "consolidated" else "not_comparable_scope"
                           for a, b in zip(j["value_final"], j["value"])]
        rows.append(j)
    out = pd.concat(rows, ignore_index=True).rename(columns={
        "value_final": "value_pdf_extracted", "value": "value_vn500_ccby",
        "verification_status": "pdf_verification_status", "original_item_label": "vn500_label"})
    out["abs_diff"] = (out["value_pdf_extracted"] - out["value_vn500_ccby"]).abs()
    out.to_csv(REPORTS / "cross_source_validation.csv", index=False)
    c = out[out["statement_type_pdf"] == "consolidated"]
    log.info("consolidated comparisons: %d; %s", len(c), c["comparison"].value_counts().to_dict())
    return out


if __name__ == "__main__":
    main()
