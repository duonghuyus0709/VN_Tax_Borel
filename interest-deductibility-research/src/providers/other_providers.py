"""Providers that are registered for completeness but are not used for data in this
project, each with the verified reason. They raise NotSupported on every call.

Findings date: 2026-12-01.
"""
from __future__ import annotations

from src.providers.base_provider import BaseProvider


class FiinQuantProvider(BaseProvider):
    """Wrapper marker for the existing FiinQuantX pipeline (src/fetch_*.py), which is kept."""
    name = "fiinquant"
    capabilities = {k: {"status": "blocked",
                        "note": "service period ended 30/11/2026; package limited to 2021+; runtime SDK 0.1.73 "
                                "lacks get_financial_statement (see api_capability_report.json). "
                                "Project budget excludes renewal."}
                    for k in ["get_company_universe", "get_company_information", "get_income_statement",
                              "get_balance_sheet", "get_cash_flow_statement", "get_financial_ratios",
                              "get_market_data"]}


class VnstockProvider(BaseProvider):
    """Vnstock generation 6 (licence: Community edition for personal/study/research use).
    Statements are documented only via source 'fhsc', which needs the user's own FHSC
    API key; without a paid Vnstock package only level-1 (reduced) line items are
    returned; no separate/consolidated selector is documented. Generations < 6 stopped
    working on 10/11/2026. Not installed: requires a user-obtained FHSC key."""
    name = "vnstock"
    capabilities = {
        "get_income_statement": {"status": "requires_key",
            "note": "source='fhsc' needs FHSC_API_KEY; Community returns reduced level-1 items only"},
        "get_balance_sheet": {"status": "requires_key", "note": "as above"},
        "get_cash_flow_statement": {"status": "requires_key", "note": "as above"},
        "get_market_data": {"status": "requires_key", "note": "Market(source) needs a source account/key"},
        "separate_statements": {"status": "not_documented", "note": "company_type selects industry template only"},
    }


class VietstockPublicProvider(BaseProvider):
    """finance.vietstock.vn: robots.txt disallows /export (checked 2026-12-01). Access
    conditions for financial tables and documents were NOT tested. Not used in this phase."""
    name = "vietstock_public"
    capabilities = {"all": {"status": "not_used", "note": "terms not reviewed for bulk use; /export disallowed by robots.txt"}}


class HoseDisclosureProvider(BaseProvider):
    """hsx.vn: robots.txt allows all (checked). Disclosure attachments are a
    candidate fallback source for documents missing on CafeF; not yet implemented."""
    name = "hose_disclosure"
    capabilities = {"get_financial_report_documents": {"status": "untested",
                    "note": "robots allow; listing structure not yet examined"}}


class HnxDisclosureProvider(BaseProvider):
    """hnx.vn: no robots.txt (404). Candidate fallback; not yet implemented."""
    name = "hnx_disclosure"
    capabilities = {"get_financial_report_documents": {"status": "untested", "note": "not yet examined"}}


class CompanyIrProvider(BaseProvider):
    """Issuer investor-relations pages. Used manually for documents missing elsewhere."""
    name = "company_ir"
    capabilities = {"get_financial_report_documents": {"status": "manual",
                    "note": "per-issuer site structures; manual retrieval with URL recorded"}}
