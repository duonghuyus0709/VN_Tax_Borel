"""data.thebulltrust.com (F-Fin, FPT University Can Tho) open data portal.

Licence stated by the portal: CC BY 4.0 (llms.txt, retrieved 2026-12-01).
Provenance stated in the workbook ('Thông_Tin' sheet): "vnstock / VCI (VCSC – FiinTrade)",
units "VND (Đồng) theo BCTC", years 2018-2025. The portal's CC BY licence cannot grant
rights the upstream source did not grant; data are used for research cross-checks only
and are not redistributed by this project.

Statement scope: the income statement contains minority-interest and parent-shareholder
lines, i.e. CONSOLIDATED statements. It is never used as separate-statement data.
"""
from __future__ import annotations

import pandas as pd

from src.common import RAW, now_utc
from src.providers.base_provider import BaseProvider, PoliteSession, sha256_file

URL = "https://data.thebulltrust.com/VN500_Full_Database.xlsx"
LOCAL = RAW / "thebulltrust" / "VN500_Full_Database.xlsx"
SHEETS = {"balancesheet": "Cân_Đối_Kế_Toán", "incomestatement": "Kết_Quả_Kinh_Doanh",
          "cashflow": "Lưu_Chuyển_Tiền_Tệ"}


class TheBullTrustProvider(BaseProvider):
    name = "thebulltrust"
    capabilities = {
        "get_income_statement": {"status": "supported", "note": "VN500, consolidated, annual 2018-2025, VND"},
        "get_balance_sheet": {"status": "supported", "note": "as above"},
        "get_cash_flow_statement": {"status": "supported", "note": "as above"},
        "get_market_data": {"status": "supported", "note": "daily OHLCV 2021-2026; annual average price 2016-2026"},
        "get_financial_report_documents": {"status": "untested",
            "note": "639 audited consolidated PDFs 2018-2025 for VN100 (pdf-download page)"},
        "separate_statements": {"status": "not_supported", "note": "consolidated only"},
        "history_before_2018": {"status": "not_supported", "note": "statements start 2018"},
    }

    def ensure_file(self) -> str:
        if not LOCAL.exists():
            LOCAL.parent.mkdir(parents=True, exist_ok=True)
            r = PoliteSession(3).get(URL)
            LOCAL.write_bytes(r.content)
        return sha256_file(LOCAL)

    def statements_long(self) -> pd.DataFrame:
        sha = self.ensure_file()
        frames = []
        for st, sh in SHEETS.items():
            d = pd.read_excel(LOCAL, sheet_name=sh, dtype={"Ticker": str})
            d = d.melt(id_vars=["Ticker", "Chỉ tiêu", "Đơn vị"], var_name="fiscal_year", value_name="value")
            d["statement"] = st
            frames.append(d)
        out = pd.concat(frames, ignore_index=True).rename(
            columns={"Ticker": "ticker", "Chỉ tiêu": "original_item_label", "Đơn vị": "original_unit"})
        out["fiscal_year"] = pd.to_numeric(out["fiscal_year"], errors="coerce").astype("Int64")
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        out = out.assign(source_provider=self.name, source_url=URL, source_document="VN500_Full_Database.xlsx",
                         checksum=sha, retrieval_timestamp=now_utc(), statement_type="consolidated",
                         audit_status="unknown", verification_status="unverified")
        return out

    def get_income_statement(self, ticker=None, **kw):
        d = self.statements_long()
        d = d[d["statement"] == "incomestatement"]
        return d if ticker is None else d[d["ticker"] == ticker.upper()]
