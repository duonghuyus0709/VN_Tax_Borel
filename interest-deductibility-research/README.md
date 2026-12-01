# Interest Deductibility Research: Data Pipeline

Data infrastructure for *Tax Shields and Real Investment: Quasi-Experimental Evidence from
Vietnam's Interest Deductibility Reform* (ND 20/2017, ND 68/2020, ND 132/2020).

Source: FiinQuantX SDK (FiinGroup), version 0.1.73, using the researcher's own licensed account.
Vendor data are git-ignored and must not be redistributed.

## Status as of 2026-12-01

| Item | Status |
|---|---|
| SDK installed and introspected | done. Signatures come from runtime `inspect` and the shipped `.pyi` stubs, because module bodies are obfuscated |
| Login with the researcher's account | **pending**: credentials not yet provided |
| FiinQuant MCP connector (claude.ai) | unusable: returned HTTP 401 "Provider service has expired" for `BasicInfor`. Financial-statement calls came back empty, including HPG consolidated 2023 |
| Field mapping | not built yet. It is built from real responses, and no provider field code is hard-coded |
| Ownership, related-party and tax-return variables | no SDK endpoint, so these need manual collection (templates are in `data/raw/{ownership,related_party}/`) |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://fiinquant.github.io/fiinquantx/simple -r requirements.txt
cp .env.example .env        # then edit .env locally; it is git-ignored
python -m src.authentication   # prints login_ok: True/False and never prints secrets
```

## Phases

```bash
python -m src.run_pipeline discover   # 1-2  login, ~25 small probe calls, field catalog, proposed mapping
# -> review data/metadata/api_capability_report.json
# -> review data/metadata/financial_item_mapping.csv: set status=confirmed / rejected / unavailable
python -m src.run_pipeline pilot      # 3    universe + stratified 80-firm pilot (seed 20170501)
python -m src.run_pipeline build --allow-proposed   # pilot QA only; outputs flagged mapping_status=proposed
# 4: hand-check pilot values against audited FS (PDF) for >= 10 firm-years; record in reports/
python -m src.run_pipeline full       # 5    full extraction (sequential, throttled, resumable)
python -m src.run_pipeline build      # 6-7  normalise, QA, panel, feasibility audit
```

Every provider call is checkpointed in `data/raw/<dataset>/<task>.json.gz`. The checkpoint holds the
untouched payload and its provenance: request, timestamps, SDK version and SHA-256. Each call is also
logged in `data/metadata/call_manifest.jsonl`. Re-running skips completed calls. Failed calls are
retried with exponential back-off. Auth and permission errors are not retried and are labelled
`permission_denied` / `auth_error`, never treated as missing data.

## Key design decisions

* **Separate vs consolidated statements.** These are separate datasets and are never mixed within a
  firm-year. The main panel uses separate statements, because that is the CIT-assessed legal entity.
* **No invented field codes.** `configs/financial_item_mapping.yaml` holds only keyword rules and VAS
  codes. Provider paths are discovered from responses and must be confirmed by a person.
* **Missing data taxonomy.** Each cell is one of: observed, null_in_row, field_absent, row_absent,
  permission_denied, call_failed, unmapped. Nothing is filled with zero.
* **Sign conventions.** These are inferred from the data (share of negative values) and written to
  `data/metadata/sign_conventions_*.json`. Values with an anomalous sign are flagged, not flipped.
* **Quarterly basis.** YTD vs standalone reporting is tested empirically by comparing Q4 and ΣQ against
  the annual figure. Only flows are differenced.
* **Tax EBITDA.** `operating_profit + interest + D&A`. D&A comes only from the cash-flow add-back, which
  avoids double counting. If deposit and lending interest income are not reported separately, net
  interest is given as bounds only. The lower bound uses CF code 27, which also contains dividends.
* **Exposure.** Built from pre-reform data only: 2016 for the 2017 tightening, 2017-18 for the 2020
  relaxation, with sensitivity windows. Firm-years with EBITDA ≤ 0, net interest ≤ 0, or a missing
  component are excluded from the main measure and flagged.
* **Policy scope.** Each firm is `verified` (tax record), `proxy` (files consolidated FS in 2015-16,
  or FS notes show related-party transactions), or `unknown`. Unknown firms are never put in the
  control group by default.
* **Raw data are never winsorised.** A separate `research_panel_annual_winsorized.parquet` holds the
  1/99 by-year winsorised versions.
* **Feasibility verdict.** The GO / CONDITIONAL GO / NO-GO criteria were fixed in
  `src/feasibility_audit.py` before any data were seen.

## Policy timing (`configs/research_config.yaml`)

| Decree | Signed | Effective | First tax year | Rule |
|---|---|---|---|---|
| 20/2017 | 2017-02-24 | 2017-05-01 | 2017 | 20% × EBITDA, gross interest |
| 68/2020 | 2020-06-24 | 2020-06-24 | 2019 (retroactive) | 30%, net interest, 5-year carry-forward |
| 132/2020 | 2020-11-05 | 2020-12-20 | 2020 | replaces ND20/68 framework |

Check the dates against the official gazette before submission. Event time is given both relative to
2020 (`event_time_2020`) and relative to the 2019 tax year (`post_relax_taxyear`).

## Free-source data layer (added 2026-12-01; data budget 0 VND)

FiinQuant is blocked: the service expired and the package only reaches 2021 onward. The FiinQuant
code stays in place, and `src/providers/other_providers.py` documents why that provider is blocked.
Data now come from **issuers' original audited financial statements**: PDFs linked from CafeF's public
"Tài liệu" page and served as static files from CafeF's CDN. Text is extracted with a local, free OCR
stack (PyMuPDF and Tesseract `vie`).

```bash
python -m src.acquire_documents --tickers-file data/metadata/pilot_free.csv --kind annual_separate
python -m src.extract_documents --workers 6     # primary statements, VAS line codes, identity checks
python -m src.extract_notes --workers 3         # notes: deposit/lending interest, RP, tax-scope evidence
python -m src.build_free_panel                  # cross-report verification -> annual_financial_*.parquet
python -m src.cross_source_validation           # vs CC BY 4.0 VN500 (consolidated only)
python -m src.treatment_evidence                # treatment_evidence_register.csv
python -m src.free_item_mapping
python -m src.build_panel && python -m src.validate_data && python -m src.feasibility_audit
python -m src.free_source_report
```

Access rules enforced in `src/providers/base_provider.py`:
- robots.txt is checked before any request.
- Requests to each host are sequential and throttled.
- Only public pages and static files are fetched.
- Undocumented JSON back-ends are never called (CafeF `apiweb` included).
- Logins and paywalls are never bypassed.

Verification layers for every extracted value:
1. OCR voting over 4 renderings of the cell.
2. The statement's own arithmetic identities. A value is repaired only when exactly one candidate
   satisfies the identity; the repair is logged.
3. Cross-statement checks: IS code 23 against CF code 06, and IS code 50 against CF code 01.
4. Cross-report checks: year t in report t against the comparative column in report t+1.
5. Cross-source checks against VN500 (CC BY 4.0), for consolidated statements only.

The scope of each statement ("riêng" or "hợp nhất") is read from the PDF itself, not only from
CafeF's label. Treatment evidence quotes the source text verbatim and gives page numbers; having
subsidiaries is never used as evidence of scope.
