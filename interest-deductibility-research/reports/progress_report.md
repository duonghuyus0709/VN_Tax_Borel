# Progress report: 2026-12-01

## Phase 1: API discovery. Done; data access blocked
- Login succeeded with the researcher's account (SDK 0.1.73, the latest on FiinGroup's index).
- Token entitlements:
  - Package: `FiinQuant.Premium`.
  - **Service period: 16/11/2026 to 30/11/2026, so it had expired when the audit ran.**
- Every data endpoint the token lists was tested. All of them refused the request:
  - TickerList: "Service has expired."
  - BasicInfor: HTTP 401.
  - get_ratios: "Service has expired."
  - Fetch_Trading_Data: "Permission error: Service has expired."
- The provider also said: "Your package FiinQuant.Premium can't access data for ... 2013, 2019.
  You can only access from 2021 to present". `valid_number_of_years = 5`.
- At runtime, `FundamentalAnalysis` in 0.1.73 has **no `get_financial_statement`**. Only `get_ratios`
  exists, even though the `.pyi` stub and the docs declare it. No private endpoint was used as a workaround.
- The FiinQuant documentation does not state history limits per package. Upgrade contact:
  info@fiinquant.vn, 0886 911 000.
- Evidence: `data/metadata/api_capability_report.json`, `data/raw/_discovery/`, `data/metadata/call_manifest.jsonl`.

## Pipeline fixes made during Phase 1
1. The SDK prints access errors and returns empty results instead of raising. Printed output is now
   captured. An empty result that comes with such a message is classified as `auth_error` or
   `permission_denied` and is **not checkpointed**. Before the fix, one probe had been mislabelled
   "empty". That probe was deleted and a correction was added to the manifest.
2. SDK interface errors (AttributeError, TypeError, ...) are no longer retried.
3. Pre-flight entitlement check: if the service has expired, fetch scripts stop before making any call.
   Tested: `run_pipeline pilot` stopped and wrote 0 checkpoints.
4. Policy scope no longer uses "files consolidated FS" as a proxy. That flag is kept as a descriptive
   variable only (`has_consolidated_fs_2015_16`).

## Phase 2: Mapping. Not verifiable
- 93 canonical variables, all `UNVERIFIED`, because no response could be obtained. 15 are flagged P0.
- No field code was guessed.

## Phases 3-5: Pilot, full extraction, validation. Not run
- These phases are blocked by the expired service. They also could not cover 2013-2020 under the
  current package. Zero observations were retrieved.

## Phase 6: Treatment identification. Done (design-level)
- `reports/treatment_identification_assessment.html` and `reports/external_data_requirements.csv`
  (21 variables, P0/P1/P2) were produced.
- Later reforms are recorded as UNVERIFIED in `configs/research_config.yaml`:
  - ND20/2025: effective 27/03/2025, applies from tax year 2024.
  - CIT Law 67/2025 and ND320/2025.
  - ND255/2026.

## Phase 7: Deliverables
- See `reports/deliverables_status.csv`. No data deliverable was produced, and no placeholder data was created.
- Feasibility verdict: **NO-GO with the current data source (FiinQuant.Premium)**. This is a verdict on
  data access, not on the research question.
