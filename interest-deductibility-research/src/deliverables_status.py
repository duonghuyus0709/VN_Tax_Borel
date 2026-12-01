"""Writes reports/unavailable_fields.csv and reports/deliverables_status.csv.

A deliverable that could not be produced from legitimately retrieved data is
reported with its reason; no placeholder data file is ever created.
"""
from __future__ import annotations

import json

import pandas as pd

from src.common import DB_PATH, METADATA, PROCESSED, REPORTS, get_logger, load_yaml, now_utc

log = get_logger("deliverables_status")

MASTER_NOT_IN_SDK = ["established_date", "listing_date", "delisting_date", "listing_status", "province",
                     "parent_company", "fiscal_year_end", "employee_count"]
OWNERSHIP = ["state_ownership", "foreign_ownership", "institutional_ownership", "largest_shareholder_pct",
             "parent_ownership_pct", "top5_shareholders_pct", "ultimate_owner", "business_group_flag",
             "auditor_name", "audit_opinion", "export_revenue"]
MANUAL_SRC = {
    "established_date": "Business registration (dangkykinhdoanh.gov.vn) / prospectus / annual report",
    "listing_date": "HOSE/HNX listing decisions", "delisting_date": "HOSE/HNX delisting decisions",
    "listing_status": "HOSE/HNX", "province": "Business registration", "parent_company": "FS note: corporate information",
    "fiscal_year_end": "FS note: accounting period", "employee_count": "Annual report / FS general information",
}

DELIVERABLES = {
    "company_master.parquet": PROCESSED, "annual_financial_separate.parquet": PROCESSED,
    "annual_financial_consolidated.parquet": PROCESSED, "quarterly_financial_separate.parquet": PROCESSED,
    "quarterly_financial_consolidated.parquet": PROCESSED, "ownership_history.parquet": PROCESSED,
    "market_monthly.parquet": PROCESSED, "related_party_transactions.parquet": PROCESSED,
    "tax_specific_variables.parquet": PROCESSED, "research_panel_annual.parquet": PROCESSED,
    "research_panel_quarterly.parquet": PROCESSED, "research_panel_annual.dta": PROCESSED,
    "research_panel_quarterly.dta": PROCESSED, "research_panel_annual.csv": PROCESSED,
    "financial_item_mapping.csv": METADATA, "data_dictionary.xlsx": REPORTS,
    "data_coverage_report.xlsx": REPORTS, "missing_data_report.xlsx": REPORTS,
    "sample_selection_report.csv": REPORTS, "policy_exposure_diagnostics.html": REPORTS,
    "data_quality_report.html": REPORTS, "research_feasibility_report.html": REPORTS,
    "unavailable_fields.csv": REPORTS, "api_capability_report.json": METADATA,
    "external_data_requirements.csv": REPORTS, "treatment_identification_assessment.html": REPORTS,
    "progress_report.md": REPORTS,
    "free_source_capability_report.html": REPORTS, "free_source_comparison.csv": REPORTS,
    "historical_company_universe.parquet": PROCESSED, "document_manifest.csv": METADATA,
    "extracted_financial_statements.parquet": PROCESSED, "extracted_related_party_transactions.parquet": PROCESSED,
    "cross_source_validation.csv": REPORTS, "treatment_evidence_register.csv": REPORTS,
    "tax_specific_variables_disclosed.parquet": PROCESSED, "pilot_assessment.csv": REPORTS,
}


def unavailable() -> pd.DataFrame:
    spec = load_yaml("financial_item_mapping.yaml")
    mp = METADATA / "financial_item_mapping.csv"
    m = pd.read_csv(mp, dtype=str) if mp.exists() else pd.DataFrame(columns=["canonical", "status"])
    cat_exists = (METADATA / "provider_field_catalog.parquet").exists()
    rows = []
    for sec in ("income_statement", "balance_sheet", "cash_flow"):
        for v, s in spec[sec].items():
            st = set(m.loc[m["canonical"] == v, "status"])
            if "confirmed" in st:
                continue
            reason = ("not_yet_discovered (no provider response catalogued)" if not cat_exists else
                      "marked unavailable by researcher" if "unavailable" in st else
                      "proposed match awaiting confirmation" if "proposed" in st else
                      "no matching field in provider catalog")
            rows.append({"variable": v, "group": sec, "reason": reason,
                         "alternative_source": s.get("source_if_missing", "FS line item (VAS code " + str(s.get("vas_code")) + ")")})
    for v, s in spec["related_party_tax"].items():
        rows.append({"variable": v, "group": "related_party_tax", "reason": "no FiinQuantX endpoint (v0.1.73)",
                     "alternative_source": s["source_if_missing"], "evidence_required": s["evidence"]})
    for v in MASTER_NOT_IN_SDK:
        rows.append({"variable": v, "group": "company_master", "reason": "not returned by BasicInfor (docs 1.9)",
                     "alternative_source": MANUAL_SRC[v]})
    for v in OWNERSHIP:
        rows.append({"variable": v, "group": "ownership", "reason": "no FiinQuantX endpoint (v0.1.73)",
                     "alternative_source": "Annual/governance reports, exchange disclosures as of each fiscal year-end"})
    rows.append({"variable": "shares_outstanding", "group": "market",
                 "reason": "not a documented Fetch_Trading_Data field; proxy = contributed_capital / 10,000 VND",
                 "alternative_source": "Ratio endpoint if catalogued; VSD/exchange listing data"})
    return pd.DataFrame(rows)


def main():
    u = unavailable()
    u.to_csv(REPORTS / "unavailable_fields.csv", index=False)
    rows = []
    for f, d in DELIVERABLES.items():
        p = d / f
        rows.append({"deliverable": f, "exists": p.exists(), "path": str(p.relative_to(d.parents[1] if d != REPORTS else d.parent))})
    rows.append({"deliverable": "research.duckdb", "exists": DB_PATH.exists(), "path": "database/research.duckdb"})
    st = pd.DataFrame(rows)
    api = METADATA / "api_capability_report.json"
    auth = json.loads(api.read_text()).get("authentication", {}) if api.exists() else {}
    ent = auth.get("entitlement", {})
    blocked = ent.get("service_active") is False
    st["reason_if_missing"] = st.apply(lambda r: "" if r["exists"] else (
        "FiinQuant login not yet performed" if not auth.get("login_ok") else
        "manual collection required (no SDK endpoint); service also expired" if blocked and r["deliverable"] in ("ownership_history.parquet", "related_party_transactions.parquet") else
        f"not produced: FiinQuant service expired {ent.get('end_date')} (all data endpoints return 'Service has expired'); "
        "package limited to 2021+; runtime SDK lacks get_financial_statement" if blocked else
        "requires manual collection (no SDK endpoint)" if r["deliverable"] in ("ownership_history.parquet", "related_party_transactions.parquet")
        else "upstream step not yet run / no confirmed mapping"), axis=1)
    st["checked_at"] = now_utc()
    st.to_csv(REPORTS / "deliverables_status.csv", index=False)
    log.info("deliverables present: %d / %d", int(st["exists"].sum()), len(st))
    print(st.to_string(index=False))


if __name__ == "__main__":
    main()
