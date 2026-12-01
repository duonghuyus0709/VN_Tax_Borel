"""Treatment Evidence Register.

reports/treatment_evidence_register.csv   one row per evidence item (long format)
reports/treatment_scope_firm_year.csv     one row per processed document (firm-year summary)

Fields (long): firm_id, ticker, fiscal_year, legal_document, legal_article, evidence_type,
evidence_text, document_path, document_url, page_number, statement_type, disclosed_amount,
amount_type, verification_status, review_required, scope_class

scope_class per evidence item
  VERIFIED_IN_SCOPE      positive disallowed-interest amount (tax effect or expense base),
                         a carry-forward table row/total for disallowed interest, or a
                         retroactive ND68 adjustment line
  VERIFIED_OUT_OF_SCOPE  explicit statement that the firm has no related-party transactions
                         within the decree / is not subject to the cap
  NEEDS_REVIEW           decree citation or cap heading without a classifiable amount
  PROXY_IN_SCOPE         accounting (VAS 26) related-party borrowing/lending/interest only
Firm-year class = highest-priority item; UNKNOWN when nothing relevant is found.
Absence of evidence is never coded as out of scope. Having subsidiaries or filing
consolidated statements is never used.
"""
from __future__ import annotations

import re

import pandas as pd

from src.common import METADATA, PROCESSED, REPORTS, get_logger
from src.pdf_extract import strip

log = get_logger("treatment_evidence")
PRIORITY = ["VERIFIED_IN_SCOPE", "VERIFIED_OUT_OF_SCOPE", "NEEDS_REVIEW", "PROXY_IN_SCOPE", "UNKNOWN"]
NEG = re.compile(r"khong (phat sinh|co) giao dich lien ket|khong thuoc (doi tuong|pham vi).{0,40}(nghi dinh|giao dich lien ket)")
LEGAL_MAP = {"ND20_2017": "Decree 20/2017/ND-CP", "ND68_2020": "Decree 68/2020/ND-CP",
             "ND132_2020": "Decree 132/2020/ND-CP", "ND20_2025": "Decree 20/2025/ND-CP"}


def classify(r) -> str:
    t, amt = r["evidence_type"], r.get("disclosed_amount")
    if NEG.search(strip(str(r["evidence_text"]))):
        return "VERIFIED_OUT_OF_SCOPE"
    if t == "recon_line":
        return "VERIFIED_IN_SCOPE" if pd.notna(amt) and amt > 0 else "NEEDS_REVIEW"
    if t in ("carryforward_row", "carryforward_total"):
        return "VERIFIED_IN_SCOPE"
    if t == "retroactive_line":
        return "VERIFIED_IN_SCOPE" if pd.notna(amt) and amt != 0 else "NEEDS_REVIEW"
    if t in ("decree_citation", "carryforward_heading"):
        return "NEEDS_REVIEW"
    if t == "rp_loan":
        return "PROXY_IN_SCOPE"
    return "NONE"


def main():
    td = pd.read_parquet(PROCESSED / "tax_disclosure_evidence.parquet")
    td = td[td["evidence_type"] != "statutory_rate"].copy()
    td["disclosed_amount"] = td["amount_current"].where(td["evidence_type"].isin(["recon_line", "retroactive_line"]),
                                                       td.get("generated", td.get("remaining")))
    if "remaining" in td:
        td.loc[td["evidence_type"] == "carryforward_total", "disclosed_amount"] = td.loc[td["evidence_type"] == "carryforward_total", "remaining"]
    td["amount_type"] = td["amount_type"].where(td["evidence_type"] != "carryforward_total", "expense_base_closing_balance")
    ne = pd.read_parquet(PROCESSED / "note_evidence.parquet")
    rp = ne[ne["rule"] == "related_party_loan"].copy()
    rp = rp.rename(columns={"evidence_line": "evidence_text", "amount_current": "disclosed_amount"})
    rp["evidence_type"], rp["amount_type"], rp["legal_document"] = "rp_loan", "accounting_rp_amount", "VAS 26 (accounting)"
    man = pd.read_csv(METADATA / "document_manifest.csv", dtype=str)[["sha256", "document_url"]].rename(columns={"sha256": "checksum"})
    rp = rp.merge(man, on="checksum", how="left")
    cols = ["ticker", "report_fiscal_year", "statement_type", "evidence_type", "evidence_text", "source_document",
            "document_url", "page_number", "disclosed_amount", "amount_type", "legal_document", "legal_article",
            "review_required", "checksum"]
    reg = pd.concat([td.reindex(columns=cols), rp.reindex(columns=cols)], ignore_index=True)
    reg = reg.rename(columns={"report_fiscal_year": "fiscal_year", "source_document": "document_path"})
    reg["firm_id"] = "TICKER_" + reg["ticker"]
    reg["legal_document"] = reg["legal_document"].map(
        lambda s: ",".join(LEGAL_MAP.get(x, x) for x in str(s).split(",")) if isinstance(s, str) else None)
    reg["scope_class"] = reg.apply(classify, axis=1)
    reg = reg[reg["scope_class"] != "NONE"]
    cons = PROCESSED / "nondeductible_interest_consensus.parquet"
    reg["verification_status"] = "single_ocr_pass"
    if cons.exists():
        c = pd.read_parquet(cons)
        ok = set(zip(c.loc[c["verification_status"] == "consensus_verified", "ticker"],
                     c.loc[c["verification_status"] == "consensus_verified", "origin_year"]))
        m = reg["evidence_type"].isin(["recon_line", "carryforward_row"]) & \
            pd.Series([(t, y) in ok for t, y in zip(reg["ticker"], reg["fiscal_year"])], index=reg.index)
        reg.loc[m, "verification_status"] = "consensus_verified_firm_year"
    reg["review_required"] = reg["review_required"].fillna(False).astype(bool) | reg["scope_class"].eq("NEEDS_REVIEW")
    rv = METADATA / "treatment_manual_review.csv"
    if rv.exists():
        man_rev = pd.read_csv(rv)
        reg = reg.merge(man_rev, on=["ticker", "fiscal_year", "evidence_type", "page_number"], how="left")
        reg["scope_class"] = reg.get("manual_scope_class", reg["scope_class"]).fillna(reg["scope_class"])
    out_cols = ["firm_id", "ticker", "fiscal_year", "legal_document", "legal_article", "evidence_type", "evidence_text",
                "document_path", "document_url", "page_number", "statement_type", "disclosed_amount", "amount_type",
                "verification_status", "review_required", "scope_class"]
    reg = reg.sort_values(["ticker", "fiscal_year", "evidence_type"])
    reg[out_cols].to_csv(REPORTS / "treatment_evidence_register.csv", index=False)
    reg[out_cols].to_parquet(PROCESSED / "treatment_evidence_register.parquet", index=False)
    docs = ne.drop_duplicates("checksum")[["ticker", "report_fiscal_year", "statement_type", "checksum"]].rename(
        columns={"report_fiscal_year": "fiscal_year"})
    best = reg.groupby("checksum")["scope_class"].agg(lambda s: next(c for c in PRIORITY if c in set(s)) if len(s) else "UNKNOWN")
    docs["scope_class"] = docs["checksum"].map(best).fillna("UNKNOWN")
    docs["firm_id"] = "TICKER_" + docs["ticker"]
    docs.sort_values(["ticker", "fiscal_year"]).to_csv(REPORTS / "treatment_scope_firm_year.csv", index=False)
    log.info("register items %d; firm-year classes %s", len(reg), docs["scope_class"].value_counts().to_dict())
    return reg, docs


if __name__ == "__main__":
    main()
