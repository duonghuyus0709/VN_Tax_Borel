"""Assemble canonical annual statement tables from free-source extractions.

Inputs : data/processed/extracted_financial_statements.parquet  (PDF statements)
         data/processed/note_evidence.parquet                  (notes: deposit/lending interest)
Outputs: data/processed/annual_financial_separate.parquet       (same schema as the FiinQuant path,
         data/processed/annual_financial_consolidated.parquet    plus provenance columns)
         data/processed/value_provenance_annual.parquet          one row per firm-year-variable
         reports/cross_report_validation.csv                    report t 'current' vs report t+1 'prior'

Value selection per (ticker, fiscal_year, statement_type, canonical):
  1. the 'current' column of the fiscal-year report (original, audited);
  2. checked against the 'prior' column of the next year's report;
     equal -> cross_report_verified; different -> both kept, flag 'restated_or_ocr_conflict'
     (the original-report value is retained; it is not overwritten by the later one);
  3. if the original value is missing/low-confidence and the next report's prior value is
     high-confidence, the latter is used with source 'next_report_comparative'.
Separate and consolidated statements are never mixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import PROCESSED, REPORTS, get_logger

log = get_logger("build_free_panel")
CONF_RANK = {"high": 3, "medium": 2, "low": 1}


def select_values(x: pd.DataFrame) -> pd.DataFrame:
    x = x[x["canonical"].notna() & x["statement_type"].isin(["separate", "consolidated"])].copy()
    x["conf_rank"] = x["extraction_confidence"].map(CONF_RANK).fillna(0)
    key = ["ticker", "fiscal_year", "statement_type", "statement", "canonical"]
    cur = x[x["period_role"] == "current"].sort_values("conf_rank", ascending=False).drop_duplicates(key)
    pri = x[x["period_role"] == "prior"].sort_values("conf_rank", ascending=False).drop_duplicates(key)
    m = cur.merge(pri[key + ["value_vnd", "extraction_confidence", "source_document", "page_number"]],
                  on=key, how="outer", suffixes=("", "_next"))
    both = m["value_vnd"].notna() & m["value_vnd_next"].notna()
    eq = both & (np.abs(m["value_vnd"] - m["value_vnd_next"]) <= 2)
    m["cross_report"] = np.select([eq, both, m["value_vnd"].notna()],
                                  ["match", "conflict", "no_next_report"], "only_next_report")
    use_next = m["value_vnd"].isna() | ((m["conf_rank"] < 2) & (m["extraction_confidence_next"] == "high") & ~eq)
    m["value_final"] = np.where(use_next, m["value_vnd_next"], m["value_vnd"])
    m["value_origin"] = np.where(use_next, "next_report_comparative", "original_report")
    m["verification_status"] = np.select(
        [eq, m["cross_report"] == "conflict"],
        ["cross_report_verified", "restated_or_ocr_conflict"],
        default=np.where(use_next, m["extraction_confidence_next"].fillna("unverified"),
                         m["verification_status"].fillna("unverified")))
    m["source_reference"] = np.where(use_next,
                                     m["source_document_next"].astype(str) + "#p" + m["page_number_next"].astype(str),
                                     m["source_document"].astype(str) + "#p" + m["page_number"].astype(str))
    return m


def notes_values(ev: pd.DataFrame) -> pd.DataFrame:
    """Deposit / lending interest income from FS notes (combined line kept separately)."""
    if ev.empty:
        return pd.DataFrame()
    rules = {"deposit_and_lending_interest": "deposit_lending_interest_income_combined",
             "deposit_interest_income": "deposit_interest_income",
             "lending_interest_income": "lending_interest_income"}
    e = ev[ev["rule"].isin(rules)].copy()
    # a combined line also matches 'deposit_interest_income'; keep the more specific rule
    comb = set(zip(e.loc[e["rule"] == "deposit_and_lending_interest", "checksum"],
                   e.loc[e["rule"] == "deposit_and_lending_interest", "page_number"],
                   e.loc[e["rule"] == "deposit_and_lending_interest", "evidence_line"]))
    e = e[~((e["rule"] == "deposit_interest_income") &
            [(c, p, l) in comb for c, p, l in zip(e["checksum"], e["page_number"], e["evidence_line"])])]
    e["canonical"] = e["rule"].map(rules)
    rows = []
    for _, r in e.iterrows():
        for role, col, yr in (("current", "amount_current", r["report_fiscal_year"]),
                              ("prior", "amount_prior", r["report_fiscal_year"] - 1)):
            if pd.notna(r[col]):
                rows.append({"ticker": r["ticker"], "fiscal_year": yr, "statement_type": r["statement_type"],
                             "statement": "notes", "canonical": r["canonical"], "period_role": role,
                             "value_vnd": r[col], "extraction_confidence": "low",
                             "verification_status": "unverified", "source_document": r["source_document"],
                             "page_number": r["page_number"]})
    n = pd.DataFrame(rows)
    # several lines may match on one page (e.g. sub-totals); keep the first per key/role
    return n.drop_duplicates(["ticker", "fiscal_year", "statement_type", "canonical", "period_role"])


def mislinked_documents() -> set:
    """Documents whose printed issuer name differs from the ticker's modal printed name."""
    import difflib
    from src.common import METADATA
    from src.pdf_extract import strip
    lg = METADATA / "extraction_log.csv"
    if not lg.exists():
        return set()
    l = pd.read_csv(lg)
    l = l.dropna(subset=["issuer_name_printed"])
    l["nm"] = l["issuer_name_printed"].map(lambda s: " ".join(strip(s).replace("cong ty co phan", "").split()))
    bad = []
    for t, g in l.groupby("ticker"):
        mode = g["nm"].value_counts().index[0]
        for _, r in g.iterrows():
            sim = difflib.SequenceMatcher(None, r["nm"], mode).ratio()
            if sim < 0.6:
                bad.append({"sha256": r["sha256"], "ticker": t, "fiscal_year": r["fiscal_year"],
                            "issuer_name_printed": r["issuer_name_printed"], "modal_name": mode,
                            "similarity": round(sim, 2), "reason": "printed issuer differs from ticker's other documents"})
    pd.DataFrame(bad).to_csv(REPORTS / "excluded_documents.csv", index=False)
    return {b["sha256"] for b in bad}


def main():
    x = pd.read_parquet(PROCESSED / "extracted_financial_statements.parquet")
    bad = mislinked_documents()
    if bad:
        log.warning("excluding %d documents with mismatched issuer name (reports/excluded_documents.csv)", len(bad))
        x = x[~x["checksum"].isin(bad)]
    evp = PROCESSED / "note_evidence.parquet"
    nv = notes_values(pd.read_parquet(evp)) if evp.exists() else pd.DataFrame()
    if len(nv):
        x = pd.concat([x, nv], ignore_index=True)
    sel = select_values(x)
    sel.to_parquet(PROCESSED / "value_provenance_annual.parquet", index=False)
    crv = sel.groupby(["statement_type", "statement", "canonical"])["cross_report"].value_counts().unstack(fill_value=0)
    crv.to_csv(REPORTS / "cross_report_validation.csv")
    for st in ("separate", "consolidated"):
        s = sel[sel["statement_type"] == st]
        if s.empty:
            continue
        wide = s.pivot_table(index=["ticker", "fiscal_year"], columns="canonical", values="value_final",
                             aggfunc="first").reset_index()
        ver = s.assign(v=s["canonical"] + ":" + s["verification_status"]).groupby(["ticker", "fiscal_year"]).agg(
            n_values=("canonical", "size"),
            n_cross_report_verified=("verification_status", lambda v: int((v == "cross_report_verified").sum())),
            n_conflicts=("verification_status", lambda v: int((v == "restated_or_ocr_conflict").sum())),
            source_documents=("source_document", lambda v: "|".join(sorted(set(map(str, v)))))).reset_index()
        wide = wide.merge(ver, on=["ticker", "fiscal_year"], how="left")
        tdp = PROCESSED / "tax_specific_variables_disclosed.parquet"
        if tdp.exists():   # issuer-disclosed interest-limitation variables (CIT notes), firm-year
            td = pd.read_parquet(tdp)
            td = td[td["statement_type"] == st].drop(columns=["statement_type", "source_document", "checksum", "unit"],
                                                     errors="ignore")
            td = td.rename(columns={c: f"{c}" for c in td.columns})
            wide = wide.merge(td.drop_duplicates(["ticker", "fiscal_year"]), on=["ticker", "fiscal_year"], how="left")
        wide["fiscal_quarter"] = pd.NA
        wide["statement_type"] = st
        wide["report_version"] = "original_audited_pdf"
        wide["source_provider"] = "cafef_document+pdf_ocr"
        wide["verification_status"] = np.where(wide["n_conflicts"] > 0, "has_conflicts", "see value_provenance")
        wide.to_parquet(PROCESSED / f"annual_financial_{st}.parquet", index=False)
        log.info("annual_financial_%s: %d firm-years, %d firms, %d variables", st, len(wide),
                 wide["ticker"].nunique(), s["canonical"].nunique())


if __name__ == "__main__":
    main()
