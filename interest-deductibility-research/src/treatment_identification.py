"""Phase 6: treatment-identification assessment per reform and external data requirements.

Outputs
  reports/external_data_requirements.csv
  reports/treatment_identification_assessment.html

The assessment is about IDENTIFIABILITY given the data that can be obtained; it
does not estimate any effect. Filing consolidated statements is never used as
evidence of tax related-party scope.
"""
from __future__ import annotations

import json

import pandas as pd

from src.common import METADATA, PROCESSED, REPORTS, get_logger, load_yaml, now_utc
from src.reporting import Report

log = get_logger("treatment_identification")

# (variable, priority, needed_for, document, location in document, evidence_class, extraction_method, note)
REQ = [
    # --- P0: required to compute the legal exposure and the scope ---
    ("related_party_list", "P0", "scope", "Audited separate FS", "Note: related parties (VAS 26) - list and relationship", "financial_statement", "table parse + NER of entity names", "basis for 25% ownership / control tests"),
    ("related_party_transaction_flag", "P0", "scope", "Audited separate FS", "Note: transactions with related parties", "financial_statement", "table presence + non-zero amounts", "accounting RP is broader/narrower than tax RP (ND132 Art.5); proxy only"),
    ("related_party_borrowings", "P0", "scope; exposure", "Audited separate FS", "Note: balances with related parties; borrowings note by lender", "financial_statement", "table parse", "ND132 Art.5(2)(d): loans >=25% of owner equity and >50% of medium/long-term debt create RP"),
    ("related_party_interest_expense", "P0", "exposure", "Audited separate FS", "Note: transactions with related parties", "financial_statement", "table parse", ""),
    ("deposit_interest_income", "P0", "net interest (ND68/132)", "Audited separate FS", "Note: financial income - interest on deposits", "financial_statement", "line-item regex 'Lãi tiền gửi'", "must NOT be replaced by total financial income"),
    ("lending_interest_income", "P0", "net interest (ND68/132)", "Audited separate FS", "Note: financial income - interest on loans", "financial_statement", "line-item regex 'Lãi cho vay'", ""),
    ("interest_expense_total_incurred", "P0", "exposure", "Audited separate FS", "Note: financial expenses; borrowing-cost capitalisation note (VAS 16)", "financial_statement", "line-item regex", "IS code 23 excludes capitalised interest; tax cap applies to interest incurred"),
    ("tax_nondeductible_interest", "P0", "realised treatment (first stage)", "CIT reconciliation note / CIT finalisation return Appendix I", "Note: current CIT - adjustments for non-deductible expenses", "financial_statement (partial) / tax_record", "line-item regex 'chi phí lãi vay không được trừ'", "often aggregated; tax return is the authoritative source and is confidential"),
    ("interest_carryforward", "P0", "2020 relaxation mechanism", "CIT finalisation Appendix I (Mau 01 ND132)", "Section: interest carried forward", "tax_record", "manual / licensed access", "not in public FS in most cases"),
    ("tax_related_party_flag", "P0", "scope (verified)", "CIT finalisation Appendix I", "declaration of RP transactions", "tax_record", "manual / licensed access", "only source that verifies legal scope"),
    # --- P1: heterogeneity, controls, timing ---
    ("parent_company_borrowings", "P1", "heterogeneity (internal capital markets)", "Audited separate FS", "RP balances", "financial_statement", "table parse", ""),
    ("guaranteed_debt / guarantee_provider", "P1", "scope (ND132 Art.5(2)(d) guarantee test)", "Audited separate FS", "Borrowings note: security/guarantee", "financial_statement", "text parse", ""),
    ("taxable_income", "P1", "tax position", "Audited separate FS", "Note: current CIT reconciliation", "financial_statement", "line-item regex", ""),
    ("statutory_tax_rate / tax_incentives", "P1", "tax value of deduction", "Audited separate FS", "Note: CIT - applicable rate & incentives", "financial_statement", "text parse", "incentive firms have lower shield value"),
    ("tax_loss_carryforward", "P1", "tax exhaustion", "Audited separate FS", "Note: deferred tax / CIT", "financial_statement", "line-item regex", "loss firms gain nothing from deductibility"),
    ("retroactive_tax_refund", "P1", "2019 retroactivity (ND68)", "FY2020 audited FS", "Note: prior-year CIT adjustments", "financial_statement", "line-item regex", ""),
    ("ownership: state / foreign / largest / parent %", "P1", "controls, heterogeneity", "Annual report, governance report, exchange disclosures", "shareholder structure at FYE", "disclosure", "table parse", "point-in-time; never back-fill"),
    ("auditor_name / audit_opinion", "P1", "data quality", "Audit report", "first pages", "financial_statement", "text parse", ""),
    ("subsidiary_count", "P2", "descriptive", "Audited consolidated FS", "Note: corporate information - subsidiaries", "financial_statement", "table parse", "descriptive only; not scope evidence"),
    ("employee_count / established_date / listing & delisting dates", "P2", "controls, survivorship", "FS general information; HOSE/HNX listing decisions", "", "disclosure", "text parse", ""),
    ("labor_expense / depreciation by element", "P2", "controls", "Audited FS", "Note: production costs by element", "financial_statement", "table parse", ""),
]

REFORMS = [
    {"reform": "ND20/2017 tightening (20% of EBITDA, gross interest)", "first_tax_year": 2017,
     "baseline_years_needed": "2014-2016 (pre); 2017-2019 (post)",
     "treated_population": "firms with RP transactions under ND20 Art.3 whose gross interest > 20% x EBITDA",
     "scope_identification": "requires tax RP status; FS notes give accounting RP only (proxy)",
     "dose_measure": "simulated non-deductible interest / TA from 2016 data",
     "main_threats": "concurrent 2016-17 credit expansion; EBITDA proxy differs from tax EBITDA; capitalised interest omitted"},
    {"reform": "ND68/2020 relaxation (30%, net interest, carry-forward), retroactive to TY2019", "first_tax_year": 2019,
     "baseline_years_needed": "2017-2018 (pre); 2019-2022 (post)",
     "treated_population": "firms constrained under ND20 whose constraint loosens",
     "scope_identification": "same as 2017; plus deposit/lending interest income needed for net interest",
     "dose_measure": "simulated relief / TA from 2017-18 (2019 as sensitivity)",
     "main_threats": "COVID-19 shock in 2020; anticipation (draft decree 2019); retroactivity blurs timing"},
    {"reform": "ND20/2025 amendment (bank loans excluded from RP definition), from TY2024", "first_tax_year": 2024,
     "baseline_years_needed": "2021-2023 (pre); 2024-2026 (post)",
     "treated_population": "firms whose ONLY RP link was a bank loan/guarantee meeting the amended Art.5(2)(d) conditions (UNVERIFIED details)",
     "scope_identification": "requires knowing which RP link applied - only from tax filings or detailed borrowing notes",
     "dose_measure": "interest previously disallowed / TA for firms losing RP status",
     "main_threats": "only 1-2 post years observable (FY2024 audited; FY2025 published 2026); retroactive application; small treated group"},
    {"reform": "CIT Law 67/2025 + ND320/2025; ND255/2026 (TY2025-2026)", "first_tax_year": 2025,
     "baseline_years_needed": "2022-2024 (pre); 2025+ (post)",
     "treated_population": "UNVERIFIED: interest-cap content of the new instruments not confirmed",
     "scope_identification": "not assessable until legal content is verified",
     "dose_measure": "not definable yet",
     "main_threats": "at most FY2025 annual (and 2026 quarterly) data exist on 2026-12-01; no credible post-period for an event study"},
]


def access_summary() -> dict:
    p = METADATA / "api_capability_report.json"
    if not p.exists():
        return {}
    r = json.loads(p.read_text())
    ent = r.get("authentication", {}).get("entitlement", {})
    probes = {k: {"status": v["status"], "error": (v.get("error") or "")[:200]} for k, v in r.get("probes", {}).items()}
    return {"package": ent.get("list_package"), "service_start": ent.get("start_date"),
            "service_end": ent.get("end_date"), "service_active": ent.get("service_active"),
            "runtime_methods": r.get("sdk", {}).get("runtime_method_check"), "probes": probes}


def data_feasibility(acc: dict) -> pd.DataFrame:
    hist_limit_2021 = any("only access from 2021" in (v.get("error") or "") for v in acc.get("probes", {}).values())
    rows = []
    for rf in REFORMS:
        pre_start = int(rf["baseline_years_needed"][:4])
        fq_ok = (not hist_limit_2021) or pre_start >= 2021
        rows.append({"reform": rf["reform"],
                     "fiinquant_history_sufficient": "no (package limited to 2021+)" if not fq_ok else
                                                     ("yes, if service renewed" if hist_limit_2021 else "not yet verified"),
                     "post_years_observable_by_2026-12": max(0, min(2025, 2026) - rf["first_tax_year"] + 1),
                     "scope_verifiable_from_public_data": "no (tax filings confidential); FS-note proxy only",
                     "overall": ("NOT IDENTIFIABLE with current data source" if not fq_ok else
                                 "WEAK: too few post periods" if rf["first_tax_year"] >= 2024 else "CONDITIONAL")})
    return pd.DataFrame(rows)


def main():
    req = pd.DataFrame(REQ, columns=["variable", "priority", "needed_for", "source_document", "location",
                                     "evidence_class", "extraction_method", "note"])
    req["fiinquant_available"] = "no endpoint (SDK v0.1.73)"
    req["target_years"] = "2014-2019 first (pre/post 2017 & 2019); then 2020-2025"
    req["firm_priority_rule"] = ("rank non-financial firms by 2016 gross interest / EBITDA proxy (descending) and "
                                 "by 2017-18 average; collect top decile first, then the 20-30% band, then a random "
                                 "sample of low-interest firms for comparison")
    req.to_csv(REPORTS / "external_data_requirements.csv", index=False)

    acc = access_summary()
    rep = Report("Treatment Identification Assessment",
                 f"Generated {now_utc()}. Identifiability given obtainable data; no effects are estimated.")
    rep.h2("Data access status (from api_capability_report.json)")
    rep.table(pd.DataFrame([{k: v for k, v in acc.items() if k not in ("probes", "runtime_methods")}]))
    rep.table(pd.DataFrame([{"probe": k, **v} for k, v in acc.get("probes", {}).items()]), "Probe outcomes.")
    rep.h2("Reform-by-reform design requirements")
    rep.table(pd.DataFrame(REFORMS))
    rep.h2("Feasibility given the current data source")
    rep.table(data_feasibility(acc))
    rep.note("Policy scope: filing consolidated statements is not evidence of tax related-party scope and is "
             "not used. Without tax-return data, scope can only be proxied from audited FS notes (VAS 26), "
             "which measure accounting related parties.")
    rep.h2("Proposed extraction pipeline for FS notes (public, legally accessible documents)")
    for line in [
        "1. Document acquisition: audited separate (and consolidated) annual FS PDFs from the issuers' own "
        "disclosure pages and the exchanges' public disclosure systems (HOSE, HNX, SSC information disclosure). "
        "Respect robots.txt and terms of use; rate-limit; store PDF + URL + retrieval timestamp + SHA-256.",
        "2. Text layer: pdfplumber for digital PDFs; OCR (Tesseract, Vietnamese model) for scanned PDFs, with "
        "page-level confidence retained.",
        "3. Section location: regex/heading search for the VAS 26 related-party note ('Thông tin về các bên liên "
        "quan', 'Nghiệp vụ và số dư với các bên liên quan'), the financial income note ('Doanh thu hoạt động tài "
        "chính': 'Lãi tiền gửi', 'Lãi cho vay'), the borrowings note ('Vay và nợ thuê tài chính') and the current "
        "CIT reconciliation note.",
        "4. Table extraction: camelot/pdfplumber tables, numeric normalisation (thousand separators, parentheses "
        "as negatives, unit line 'Đơn vị tính: VND').",
        "5. Validation: reconcile extracted items with statement totals (e.g. deposit + lending interest <= "
        "financial income; RP borrowings <= total borrowings); double-entry by a second coder on a 10% random "
        "sample; disagreement rate reported.",
        "6. Output: rows in data/raw/related_party/*.csv using the template (evidence_class, source_document, "
        "page_ref), validated by src.fetch_related_party_data.",
        "7. Order of collection: firms ranked by pre-reform interest burden (see external_data_requirements.csv), "
        "years 2014-2019 first. This step runs independently of the FiinQuant extraction."]:
        rep.p(line)
    rep.save(REPORTS / "treatment_identification_assessment.html")
    log.info("wrote external_data_requirements.csv (%d rows) and assessment", len(req))


if __name__ == "__main__":
    main()
