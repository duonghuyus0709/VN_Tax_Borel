"""Structured interest-limitation disclosures from the CIT notes of audited FS.

Reads the cached page text of each processed document (no new OCR).

Evidence types (one row each, long format -> data/processed/tax_disclosure_evidence.parquet)
  recon_line            an interest-cap line inside the CIT reconciliation
                        amount_type = tax_effect   if the reconciliation starts from 'thuế TNDN
                                                   theo thuế suất' (tax-expense reconciliation),
                                      expense_base if it reconciles taxable income,
                                      unknown      otherwise (review_required)
  retroactive_line      a reconciliation line citing ND68/2020 (retroactive change)
  carryforward_row      one origin-year row of the 'chi phí lãi vay ... chưa được trừ / chuyển
                        sang' table: generated, used_to_date, expired, remaining (expense base)
  carryforward_total    the table's total row
  decree_citation       any other citation of ND20/2017, ND68/2020, ND132/2020, ND20/2025
  statutory_rate        'thuế suất ... là NN%' in the CIT note

Firm-year variables (-> data/processed/tax_specific_variables_disclosed.parquet)
  current_year_nondeductible_interest  expense base of interest disallowed for year y:
       (a) carry-forward row with origin year y (preferred), else
       (b) recon tax_effect / statutory rate  (flag derived_from_tax_effect)
  actual_nondeductible_interest        = current_year_nondeductible_interest (alias for the study)
  nondeductible_interest_tax_effect    recon_line amount (tax amount, not expense)
  interest_carryforward_generated      carry-forward row generated amount for origin year y
  interest_carryforward_closing        table total 'remaining' at end of y
  interest_carryforward_opening        closing reported in report y-1 (cross-report), else NA
  interest_carryforward_used           opening + generated - expired - closing (derived; NA if any term missing)
  interest_carryforward_expired        change in table 'expired' totals vs report y-1 (derived)
  retroactive_tax_adjustment           ND68 reconciliation line (tax amount)
  retroactive_deduction_adjustment     retroactive_tax_adjustment / statutory rate (derived; flagged)
  actual_tax_offset                    retroactive_tax_adjustment when the note states it was booked
                                       as a reduction of current CIT expense; else NA
  actual_tax_refund                    NA unless a refund ('hoàn thuế') of that adjustment is stated
  tax_scope_verified                   1 if a positive disallowed amount or a carry-forward table is
                                       disclosed; NA otherwise (absence is NOT 0)
  tax_disclosure_flag                  1 if any interest-cap line/table/citation is found in the
                                       document; 0 if the document was scanned and none found
  tax_disclosure_quality               table+reconciliation | reconciliation_only | table_only |
                                       citation_only | none
Each variable keeps source document, page, verbatim evidence, unit and statement type.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.common import INTERIM, METADATA, PROCESSED, get_logger
from src.pdf_extract import parse_amount, strip

log = get_logger("tax_disclosures")
TXT = INTERIM / "ocr_text"

# Vietnamese (accent-free) and English phrasings of an interest-cap item
CAP_PAT = re.compile(
    r"(chi phi )?lai vay.{0,25}(vuot (qua|muc|nguong)|khong duoc (khau )?tru|chua duoc (khau )?tru|"
    r"vuot muc khong che|bi khong che|duoc chuyen sang)|"
    r"(non[- ]?deductible|disallowed|excess(ive)?) (borrowing costs?|interest)|"
    r"interest (expenses? )?(exceed\w*|in excess of) .{0,20}(ebitda|threshold|cap)|"
    r"(interest|borrowing costs?) carried forward")
DECREE = {"ND20_2017": r"20\s*/\s*2017\s*/\s*n", "ND68_2020": r"68\s*/\s*2020\s*/\s*n",
          "ND132_2020": r"132\s*/\s*2020\s*/\s*n", "ND20_2025": r"20\s*/\s*2025\s*/\s*n"}
ARTICLE = re.compile(r"(khoan\s*\d+\s*)?dieu\s*\d+|article\s*\d+")
POS = re.compile(r"\(?\d{1,3}(?:[.,]\d{3}){2,}\)?|(?<![\w/])[-—–](?![\w/])")
ROW = re.compile(r"^\s*(20[12]\d)\s+(20[1-3]\d)\b(.*)$")


def amounts(s: str) -> list[float]:
    """Amounts in column order; a standalone dash = printed nil (0.0)."""
    s = re.sub(r"\d+\s*/\s*20\d{2}\s*/\s*N\S*", " ", s)
    out = []
    for tok in POS.findall(s):
        if tok in "-—–":
            out.append(0.0)
        else:
            v = parse_amount(tok)
            if v is not None:
                out.append(v)
    return out


def page_kind(a: str) -> str:
    if re.search(r"(thue tndn|thue thu nhap doanh nghiep) theo thue suat|nhan voi thue suat|at the (applicable|statutory) (tax )?rate", a):
        return "tax_effect"
    if re.search(r"thu nhap chiu thue|loi nhuan chiu thue|taxable (income|profit)", a):
        return "expense_base"
    return "unknown"


def statutory_rate(a: str) -> float | None:
    m = re.search(r"thue suat.{0,120}?(\d{2})\s*%", a)
    if m and 10 <= int(m.group(1)) <= 32:
        return int(m.group(1)) / 100
    return None


def scan_doc(sha: str, meta: dict) -> list[dict]:
    rows = []
    pages = sorted((TXT / sha).glob("p*.txt"))
    for f in pages:
        pno = int(f.stem[1:])
        raw = f.read_text(encoding="utf-8")
        lines = [l for l in raw.splitlines() if l.strip()]
        A = strip(raw)
        kind = page_kind(A)
        rate = statutory_rate(A)
        base = {**meta, "page_number": pno, "unit": "VND" if "vnd" in A or "dong" in A else "not_stated"}
        if rate:
            rows.append({**base, "evidence_type": "statutory_rate", "amount_current": rate, "amount_type": "rate",
                         "evidence_text": "thuế suất " + str(int(rate * 100)) + "% (parsed)", "legal_document": None})
        in_table = False
        for i, line in enumerate(lines):
            a = strip(line)
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            two = a + " " + strip(nxt)
            decrees = [k for k, p in DECREE.items() if re.search(p, two)]
            art = ARTICLE.search(two)
            if CAP_PAT.search(a) and re.search(r"ebitda|nghi dinh|decree|quy dinh|nguong|threshold", two) and not in_table:
                amt = amounts(line) or amounts(nxt)
                if len(amt) > 2:
                    amt = amt[-2:]
                # a heading followed by explanatory text (no amounts) opens a table section
                if not amt and re.search(r"nguong|chua duoc tru|chuyen", a):
                    in_table = True
                    rows.append({**base, "evidence_type": "carryforward_heading", "amount_current": None,
                                 "amount_type": None, "evidence_text": line[:300],
                                 "legal_document": ",".join(decrees) or None})
                    continue
                rule = ("20pct" if re.search(r"20\s*%", two) else "30pct" if re.search(r"30\s*%", two) else None)
                rows.append({**base, "evidence_type": "recon_line", "amount_type": kind,
                             "amount_current": amt[0] if amt else None, "amount_prior": amt[1] if len(amt) > 1 else None,
                             "cap_rule": rule, "legal_document": ",".join(decrees) or None,
                             "legal_article": art.group(0) if art else None,
                             "evidence_text": (line + " / " + nxt)[:400], "review_required": kind == "unknown" or not amt})
                continue
            if re.search(DECREE["ND68_2020"], a) and amounts(line) and not in_table:
                amt = amounts(line)
                ctx = strip(" ".join(lines[max(0, i - 2): i + 1]))
                rows.append({**base, "evidence_type": "retroactive_line", "amount_type": kind,
                             "amount_current": amt[0], "amount_prior": amt[1] if len(amt) > 1 else None,
                             "legal_document": "ND68_2020", "evidence_text": (" / ".join(lines[max(0, i - 1): i + 1]))[:400],
                             "booked_as_expense_reduction": bool(re.search(r"dieu chinh giam chi phi (thue )?tndn", A)),
                             "refund_stated": bool(re.search(r"hoan (lai )?thue.{0,60}(68|lai vay)", A)),
                             "context_is_tndn": "tndn" in ctx or "thue" in ctx, "review_required": kind == "unknown"})
                continue
            if in_table:
                m = ROW.match(line)
                if m:
                    amt = amounts(m.group(3))
                    big = [x for x in amt if x != 0]
                    rec = {**base, "evidence_type": "carryforward_row", "origin_year": int(m.group(1)),
                           "carry_until_year": int(m.group(2)), "amount_type": "expense_base",
                           "evidence_text": line[:300], "n_columns_parsed": len(amt),
                           "generated_candidate": big[0] if big else None}
                    if len(amt) == 4:
                        rec.update(generated=amt[0], used_to_date=amt[1], expired=amt[2], remaining=amt[3])
                        # row identity: generated + used (negative) + expired (negative) = remaining
                        rec["row_identity_ok"] = abs(amt[0] + amt[1] + amt[2] - amt[3]) <= 2
                    rec["review_required"] = not rec.get("row_identity_ok", False)
                    rows.append(rec)
                elif re.search(r"^\W*(tong cong|total)\b(?!\s*ty)", a):
                    amt = amounts(line)
                    rec = {**base, "evidence_type": "carryforward_total", "amount_type": "expense_base",
                           "evidence_text": line[:300], "n_columns_parsed": len(amt), "review_required": True}
                    if len(amt) == 4 and abs(amt[0] + amt[1] + amt[2] - amt[3]) <= 2:
                        rec.update(generated=amt[0], used_to_date=amt[1], expired=amt[2], remaining=amt[3],
                                   review_required=False)   # totals kept only if the row identity holds
                    rows.append(rec)
                    in_table = False
                elif re.search(r"^\W*\(\W*\)|cong ty chua ghi nhan|tong cong ty chua", a):
                    in_table = False
            elif decrees:
                rows.append({**base, "evidence_type": "decree_citation", "amount_current": None, "amount_type": None,
                             "legal_document": ",".join(decrees), "legal_article": art.group(0) if art else None,
                             "evidence_text": (line + " / " + nxt)[:400]})
    return rows


def consensus_generated(ev: pd.DataFrame) -> pd.DataFrame:
    """Disallowed interest by (ticker, statement_type, origin_year): vote over every report's
    carry-forward row and the reconciliation tax effect / parsed rate of the origin year."""
    rows = []
    cf = ev[ev["evidence_type"] == "carryforward_row"] if "origin_year" in ev else ev.iloc[0:0]
    for _, r in cf.iterrows():
        if pd.notna(r.get("generated_candidate")):
            rows.append((r["ticker"], r["statement_type"], int(r["origin_year"]), float(r["generated_candidate"]),
                         f"table@report{int(r['report_fiscal_year'])}", bool(r.get("row_identity_ok", False))))
    rates = ev[ev["evidence_type"] == "statutory_rate"].groupby(["ticker", "report_fiscal_year"])["amount_current"].agg(
        lambda s: s.mode().iloc[0])
    rec = ev[(ev["evidence_type"] == "recon_line") & ev["amount_current"].notna()]
    for _, r in rec.drop_duplicates(["ticker", "report_fiscal_year", "amount_current", "amount_prior"]).iterrows():
        rate = rates.get((r["ticker"], r["report_fiscal_year"]))
        for amt, yr in ((r["amount_current"], r["report_fiscal_year"]), (r.get("amount_prior"), r["report_fiscal_year"] - 1)):
            if pd.isna(amt) or amt <= 0:
                continue
            if r["amount_type"] == "tax_effect" and rate:
                rows.append((r["ticker"], r["statement_type"], int(yr), round(amt / rate), f"recon_tax_effect/rate@report{int(r['report_fiscal_year'])}", False))
            elif r["amount_type"] == "expense_base":
                rows.append((r["ticker"], r["statement_type"], int(yr), float(amt), f"recon_expense_base@report{int(r['report_fiscal_year'])}", False))
    d = pd.DataFrame(rows, columns=["ticker", "statement_type", "origin_year", "value", "source", "row_identity_ok"])
    out = []
    for k, g in d.groupby(["ticker", "statement_type", "origin_year"]):
        vals = g["value"].tolist()
        tol = 10   # tax_effect / rate is rounded to the VND; 10 VND absorbs that, not OCR digit errors
        support = {v: sum(abs(v - w) <= tol for w in vals) for v in vals}
        best = max(support, key=lambda v: (support[v], -vals.index(v)))
        n_src = support[best]
        agree = g[(g["value"] - best).abs() <= tol]
        unresolved = n_src == 1 and len(set(round(v) for v in vals)) > 1
        out.append({"ticker": k[0], "statement_type": k[1], "origin_year": k[2],
                    "value": np.nan if unresolved else best,
                    "n_supporting_sources": 0 if unresolved else n_src, "n_candidates": len(vals),
                    "supporting_sources": "" if unresolved else "|".join(agree["source"]),
                    "conflicting_values": "|".join(f"{v:,.0f}" for v in sorted(set(vals)) if unresolved or abs(v - best) > tol),
                    "verification_status": ("conflict_needs_image_review" if unresolved else
                                            "consensus_verified" if n_src >= 2 else "single_source")})
    return pd.DataFrame(out)


def firm_year(ev: pd.DataFrame, scanned: pd.DataFrame) -> pd.DataFrame:
    cons = consensus_generated(ev)
    cons.to_parquet(PROCESSED / "nondeductible_interest_consensus.parquet", index=False)
    out = []
    for _, d in scanned.iterrows():
        e = ev[ev["checksum"] == d["checksum"]]
        y = int(d["report_fiscal_year"])
        r = {"ticker": d["ticker"], "fiscal_year": y, "statement_type": d["statement_type"],
             "source_document": d["source_document"], "checksum": d["checksum"]}
        rate_rows = e[e["evidence_type"] == "statutory_rate"]["amount_current"]
        rate = float(rate_rows.mode().iloc[0]) if len(rate_rows) else np.nan
        r["statutory_rate_parsed"] = rate
        rec = e[(e["evidence_type"] == "recon_line") & e["amount_current"].notna()]
        rec = rec.drop_duplicates(["amount_current", "amount_prior"])
        te = rec[rec["amount_type"] == "tax_effect"]["amount_current"]
        eb = rec[rec["amount_type"] == "expense_base"]["amount_current"]
        r["nondeductible_interest_tax_effect"] = te.sum() if len(te) else np.nan
        cf = e[(e["evidence_type"] == "carryforward_row") & (e.get("origin_year") == y)] if "origin_year" in e else e.iloc[0:0]
        gen = cf["generated"].dropna() if "generated" in cf else pd.Series(dtype=float)
        r["interest_carryforward_generated"] = gen.iloc[0] if len(gen) else np.nan
        tot = e[e["evidence_type"] == "carryforward_total"]
        rem = tot["remaining"].dropna() if "remaining" in tot else pd.Series(dtype=float)
        exp = tot["expired"].dropna() if "expired" in tot else pd.Series(dtype=float)
        r["interest_carryforward_closing"] = rem.iloc[0] if len(rem) else np.nan
        r["_expired_cum"] = exp.iloc[0] if len(exp) else np.nan
        # current-year disallowed interest (expense base): consensus across reports first
        c = cons[(cons["ticker"] == d["ticker"]) & (cons["statement_type"] == d["statement_type"]) &
                 (cons["origin_year"] == y)] if len(cons) else cons
        if len(c) and pd.notna(c["value"].iloc[0]):
            r["interest_carryforward_generated"] = c["value"].iloc[0] if c["supporting_sources"].iloc[0].count("table@") else r["interest_carryforward_generated"]
            r["current_year_nondeductible_interest"] = c["value"].iloc[0]
            r["cyni_basis"] = "consensus:" + c["supporting_sources"].iloc[0]
            r["cyni_verification"] = c["verification_status"].iloc[0]
            r["cyni_conflicts"] = c["conflicting_values"].iloc[0]
        elif len(c):   # candidates exist but disagree: no value until checked against the page image
            r["current_year_nondeductible_interest"], r["cyni_basis"] = np.nan, "conflict"
            r["cyni_verification"] = c["verification_status"].iloc[0]
            r["cyni_conflicts"] = c["conflicting_values"].iloc[0]
        elif pd.notna(r["interest_carryforward_generated"]):
            r["current_year_nondeductible_interest"], r["cyni_basis"] = r["interest_carryforward_generated"], "carryforward_table"
        elif len(eb):
            r["current_year_nondeductible_interest"], r["cyni_basis"] = eb.sum(), "reconciliation_expense_base"
        elif len(te) and pd.notna(rate):
            r["current_year_nondeductible_interest"], r["cyni_basis"] = te.sum() / rate, "derived_from_tax_effect"
        else:
            r["current_year_nondeductible_interest"], r["cyni_basis"] = np.nan, None
        r["actual_nondeductible_interest"] = r["current_year_nondeductible_interest"]
        # internal check: tax effect / rate vs carry-forward generated
        if len(te) and pd.notna(rate) and pd.notna(r["interest_carryforward_generated"]):
            r["check_tax_effect_vs_table"] = bool(abs(te.sum() / rate - r["interest_carryforward_generated"]) <= 0.01 * max(1, r["interest_carryforward_generated"]))
        ret = e[e["evidence_type"] == "retroactive_line"]
        r["retroactive_tax_adjustment"] = ret["amount_current"].iloc[0] if len(ret) and (ret["amount_type"].iloc[0] == "tax_effect") else np.nan
        r["retroactive_deduction_adjustment"] = (r["retroactive_tax_adjustment"] / rate
                                                 if pd.notna(r["retroactive_tax_adjustment"]) and pd.notna(rate) else np.nan)
        booked = bool(len(ret)) and bool(ret.get("booked_as_expense_reduction", pd.Series([False])).iloc[0])
        r["actual_tax_offset"] = r["retroactive_tax_adjustment"] if booked else np.nan
        refund = bool(len(ret)) and bool(ret.get("refund_stated", pd.Series([False])).iloc[0])
        r["actual_tax_refund"] = r["retroactive_tax_adjustment"] if refund else np.nan
        has_table = (e["evidence_type"].isin(["carryforward_row", "carryforward_total"])).any()
        has_recon = len(rec) > 0
        has_cite = (e["evidence_type"] == "decree_citation").any() or (e["evidence_type"] == "carryforward_heading").any()
        pos = (te > 0).any() or (eb > 0).any() or (gen > 0).any() or (rem > 0).any()
        r["tax_scope_verified"] = 1.0 if (pos or has_table) else np.nan
        r["tax_disclosure_flag"] = int(has_table or has_recon or has_cite)
        r["tax_disclosure_quality"] = ("table+reconciliation" if has_table and has_recon else "table_only" if has_table
                                       else "reconciliation_only" if has_recon else "citation_only" if has_cite else "none")
        r["review_required"] = bool(e.get("review_required", pd.Series([False])).fillna(False).astype(bool).any())
        r["evidence_pages"] = ",".join(map(str, sorted(set(e["page_number"].astype(int))))) if len(e) else ""
        out.append(r)
    fy = pd.DataFrame(out).sort_values(["ticker", "fiscal_year"])
    # cross-report: opening = previous report's closing; used/expired derived
    fy["interest_carryforward_opening"] = fy.groupby(["ticker", "statement_type"])["interest_carryforward_closing"].shift(1).where(
        fy.groupby(["ticker", "statement_type"])["fiscal_year"].shift(1) == fy["fiscal_year"] - 1)
    prev_exp = fy.groupby(["ticker", "statement_type"])["_expired_cum"].shift(1)
    fy["interest_carryforward_expired"] = (fy["_expired_cum"] - prev_exp.fillna(0)).where(fy["_expired_cum"].notna())
    fy["interest_carryforward_used"] = (fy["interest_carryforward_opening"] + fy["interest_carryforward_generated"]
                                        - fy["interest_carryforward_expired"] - fy["interest_carryforward_closing"])
    fy["unit"] = "VND"
    return fy.drop(columns=["_expired_cum"])


def main():
    ne = pd.read_parquet(PROCESSED / "note_evidence.parquet")
    scanned = ne.drop_duplicates("checksum")[["ticker", "report_fiscal_year", "statement_type", "checksum", "source_document"]]
    man = pd.read_csv(METADATA / "document_manifest.csv", dtype=str)[["sha256", "document_url"]]
    rows = []
    for _, d in scanned.iterrows():
        rows += scan_doc(d["checksum"], d.to_dict())
    ev = pd.DataFrame(rows)
    ev = ev.merge(man.rename(columns={"sha256": "checksum"}), on="checksum", how="left")
    ev.to_parquet(PROCESSED / "tax_disclosure_evidence.parquet", index=False)
    fy = firm_year(ev, scanned)
    fy.to_parquet(PROCESSED / "tax_specific_variables_disclosed.parquet", index=False)
    log.info("tax evidence rows %d; firm-years %d; quality %s", len(ev), len(fy),
             fy["tax_disclosure_quality"].value_counts().to_dict())
    return ev, fy


if __name__ == "__main__":
    main()
