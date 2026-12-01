"""Related-party and tax-specific variables (section 5.5) and ownership (5.6).

FiinQuantX v0.1.73 exposes no endpoint for related-party notes, tax returns,
shareholder registers or audit opinions (verified by runtime introspection of
every FiinSession method; see api_capability_report.json). These variables are
therefore NOT fetched and NOT imputed. This module:

  1. writes collection templates to data/raw/related_party/ and data/raw/ownership/
     with an explicit evidence class per value;
  2. validates researcher-entered files and converts them to parquet.

Evidence classes (column `evidence_class`):
  tax_record           - from a tax return / tax-authority document legally obtained
  financial_statement  - stated in audited FS notes (page reference required)
  disclosure           - exchange disclosure, annual report, governance report
  inferred             - derived from accounting indicators (rule in `inference_rule`)
Values are never defaulted to 0: an empty cell means not collected; use
`value_status` = not_disclosed | not_applicable | collected.
"""
from __future__ import annotations

import pandas as pd

from src.common import PROCESSED, RAW, get_logger, load_yaml

log = get_logger("fetch_related_party_data")
EVIDENCE = {"tax_record", "financial_statement", "disclosure", "inferred"}
STATUS = {"collected", "not_disclosed", "not_applicable"}
TEMPLATE_COLS = ["firm_id", "ticker", "fiscal_year", "statement_type", "variable", "value",
                 "unit", "value_status", "evidence_class", "source_document", "page_ref",
                 "inference_rule", "collector", "collected_on", "notes"]
OWNERSHIP_VARS = ["state_ownership", "foreign_ownership", "institutional_ownership",
                  "largest_shareholder_pct", "parent_ownership_pct", "top5_shareholders_pct",
                  "ultimate_owner", "business_group_flag", "auditor_name", "audit_opinion",
                  "export_revenue"]


def write_templates():
    spec = load_yaml("financial_item_mapping.yaml")["related_party_tax"]
    for sub, variables in (("related_party", list(spec)), ("ownership", OWNERSHIP_VARS)):
        d = RAW / sub
        d.mkdir(parents=True, exist_ok=True)
        tpl = d / f"{sub}_collection_TEMPLATE.csv"
        pd.DataFrame(columns=TEMPLATE_COLS).to_csv(tpl, index=False)
        guide = pd.DataFrame({"variable": variables,
                              "suggested_source": [spec.get(v, {}).get("source_if_missing", "Annual report / governance report / FS notes / exchange disclosures (as of fiscal year-end)") for v in variables],
                              "required_evidence": [spec.get(v, {}).get("evidence", "disclosure") for v in variables]})
        guide.to_csv(d / f"{sub}_variable_guide.csv", index=False)
        log.info("templates written to %s", d)


def load_manual(sub: str) -> pd.DataFrame:
    files = [f for f in (RAW / sub).glob("*.csv") if "TEMPLATE" not in f.name and "guide" not in f.name]
    if not files:
        return pd.DataFrame(columns=TEMPLATE_COLS)
    df = pd.concat([pd.read_csv(f, dtype=str).assign(_file=f.name) for f in files], ignore_index=True)
    problems = []
    bad_ev = ~df["evidence_class"].isin(EVIDENCE)
    bad_st = ~df["value_status"].isin(STATUS)
    no_src = df["value_status"].eq("collected") & df["source_document"].isna()
    inf_rule = df["evidence_class"].eq("inferred") & df["inference_rule"].isna()
    for mask, msg in ((bad_ev, "invalid evidence_class"), (bad_st, "invalid value_status"),
                      (no_src, "collected value without source_document"),
                      (inf_rule, "inferred value without inference_rule")):
        if mask.any():
            problems.append(f"{msg}: {int(mask.sum())} rows")
    if problems:
        raise ValueError(f"{sub} manual data rejected: " + "; ".join(problems))
    dup = df.duplicated(["firm_id", "fiscal_year", "statement_type", "variable", "evidence_class"])
    if dup.any():
        raise ValueError(f"{sub}: {int(dup.sum())} duplicate keys")
    return df


def main():
    write_templates()
    for sub, out in (("related_party", "related_party_transactions.parquet"),
                     ("ownership", "ownership_history.parquet")):
        df = load_manual(sub)
        if len(df):
            df.to_parquet(PROCESSED / out, index=False)
            log.info("%s: %d manual rows validated", out, len(df))
        else:
            log.warning("%s: no manually collected data yet - file not produced", out)


if __name__ == "__main__":
    main()
