"""Extraction of primary statements from original (often scanned) Vietnamese FS PDFs.

Pipeline per document
  1. page classification: OCR of each page's header band -> statement kind
     (balance sheet / income statement / cash flow / notes), scope as printed
     ("riêng" / "hợp nhất"), template (TT200/2014 vs QĐ15/2006);
  2. statement pages: text layer if present, else OCR (Tesseract 'vie') as TSV;
     rows are grouped, the VAS line code ("Mã số") is located, and the two amount
     cells (current, prior period) are re-OCR'd from their crops with a numeric
     character whitelist;
  3. canonical mapping by (template, statement, code) AND a label keyword check;
  4. confidence from the statement's own arithmetic identities.

Every value keeps source_document, page_number, original_item_label, original_unit,
line code and extraction_confidence. Nothing absent from the document is inferred.
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymupdf

TESS = "/opt/homebrew/bin/tesseract"
AMT_WHITELIST = "0123456789.,()-"


def strip(s: str) -> str:
    s = unicodedata.normalize("NFD", s or "")
    return "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D").lower()


# ----------------------------------------------------------------- code maps
# (statement, template) -> code -> (canonical, label keywords (accent-free), any-of)
IS_COMMON = {
    "01": ("gross_revenue", ["doanh thu"]), "02": ("revenue_deductions", ["giam tru"]),
    "10": ("net_revenue", ["doanh thu thuan"]), "11": ("cogs", ["gia von"]),
    "20": ("gross_profit", ["loi nhuan gop"]), "21": ("financial_income", ["tai chinh"]),
    "22": ("financial_expense", ["chi phi tai chinh"]), "23": ("interest_expense", ["lai vay"]),
    "30": ("operating_profit", ["thuan tu hoat dong kinh doanh"]), "31": ("other_income", ["thu nhap khac"]),
    "32": ("other_expense", ["chi phi khac"]), "40": ("other_profit", ["loi nhuan khac"]),
    "50": ("pretax_profit", ["truoc thue"]), "51": ("current_tax_expense", ["hien hanh"]),
    "52": ("deferred_tax_expense", ["hoan lai"]), "60": ("net_profit", ["sau thue"]),
}
IS_TT200 = {**IS_COMMON, "24": ("share_of_associates", ["lien doanh", "lien ket"]),
            "25": ("selling_expense", ["ban hang"]), "26": ("administrative_expense", ["quan ly"])}
IS_QD15 = {**IS_COMMON, "24": ("selling_expense", ["ban hang"]), "25": ("administrative_expense", ["quan ly"])}

BS_TT200 = {
    "100": ("current_assets", ["ngan han"]), "110": ("cash_equivalents", ["tien"]),
    "120": ("short_term_investments", ["dau tu"]), "130": ("short_term_receivables", ["phai thu"]),
    "140": ("inventories", ["hang ton kho"]), "200": ("noncurrent_assets", ["dai han"]),
    "210": ("long_term_receivables", ["phai thu"]), "221": ("tangible_fixed_assets", ["huu hinh"]),
    "222": ("tangible_assets_gross", ["nguyen gia"]), "223": ("accumulated_depreciation", ["hao mon"]),
    "227": ("intangible_fixed_assets", ["vo hinh"]), "230": ("investment_property", ["bat dong san"]),
    "242": ("construction_in_progress", ["xay dung co ban"]), "250": ("long_term_investments", ["dau tu"]),
    "262": ("deferred_tax_assets", ["hoan lai"]), "270": ("total_assets", ["tong", "tai san"]),
    "300": ("total_liabilities", ["no phai tra"]), "310": ("current_liabilities", ["ngan han"]),
    "311": ("trade_payables", ["nguoi ban"]), "313": ("total_tax_payable", ["thue"]),
    "320": ("short_term_borrowings", ["vay"]), "330": ("noncurrent_liabilities", ["dai han"]),
    "338": ("long_term_borrowings", ["vay"]), "341": ("deferred_tax_liabilities", ["hoan lai"]),
    "400": ("total_equity", ["von chu so huu"]), "411": ("contributed_capital", ["von gop", "von dau tu"]),
    "421": ("retained_earnings", ["chua phan phoi"]), "440": ("total_liabilities_equity", ["tong"]),
}
BS_QD15 = {
    "100": ("current_assets", ["ngan han"]), "110": ("cash_equivalents", ["tien"]),
    "120": ("short_term_investments", ["dau tu"]), "130": ("short_term_receivables", ["phai thu"]),
    "140": ("inventories", ["hang ton kho"]), "200": ("noncurrent_assets", ["dai han"]),
    "210": ("long_term_receivables", ["phai thu"]), "221": ("tangible_fixed_assets", ["huu hinh"]),
    "222": ("tangible_assets_gross", ["nguyen gia"]), "223": ("accumulated_depreciation", ["hao mon"]),
    "227": ("intangible_fixed_assets", ["vo hinh"]), "230": ("construction_in_progress", ["xay dung co ban"]),
    "240": ("investment_property", ["bat dong san"]), "250": ("long_term_investments", ["dau tu"]),
    "262": ("deferred_tax_assets", ["hoan lai"]), "270": ("total_assets", ["tong", "tai san"]),
    "300": ("total_liabilities", ["no phai tra"]), "310": ("current_liabilities", ["ngan han"]),
    "311": ("short_term_borrowings", ["vay"]), "312": ("trade_payables", ["nguoi ban"]),
    "314": ("total_tax_payable", ["thue"]), "330": ("noncurrent_liabilities", ["dai han"]),
    "334": ("long_term_borrowings", ["vay"]), "335": ("deferred_tax_liabilities", ["hoan lai"]),
    "400": ("total_equity", ["von chu so huu"]), "411": ("contributed_capital", ["von dau tu", "von gop"]),
    "420": ("retained_earnings", ["chua phan phoi"]), "440": ("total_liabilities_equity", ["tong"]),
}
CF_COMMON = {
    "01": ("cf_pretax_profit", ["truoc thue"]), "02": ("depreciation_amortization", ["khau hao"]),
    "20": ("operating_cash_flow", ["kinh doanh"]), "21": ("capex_purchase", ["mua sam", "xay dung"]),
    "22": ("capex_disposal", ["thanh ly", "nhuong ban"]), "27": ("cash_interest_received", ["lai"]),
    "30": ("investing_cash_flow", ["dau tu"]), "31": ("equity_issuance", ["phat hanh", "von gop"]),
    "33": ("loan_issuance", ["vay"]), "34": ("loan_repayment", ["no goc vay", "tra no"]),
    "35": ("lease_repayment", ["thue tai chinh"]), "36": ("dividends_paid", ["co tuc"]),
    "40": ("financing_cash_flow", ["tai chinh"]), "50": ("net_cash_change", ["thuan trong"]),
    "06": ("cf_interest_expense", ["lai vay"]),
}
CF_TT200 = {**CF_COMMON, "14": ("interest_paid", ["lai vay"]), "15": ("cash_tax_paid", ["thu nhap doanh nghiep", "thue"])}
CF_QD15 = {**CF_COMMON, "13": ("interest_paid", ["lai vay"]), "14": ("cash_tax_paid", ["thu nhap doanh nghiep", "thue"])}
CODEMAP = {("incomestatement", "TT200"): IS_TT200, ("incomestatement", "QD15"): IS_QD15,
           ("balancesheet", "TT200"): BS_TT200, ("balancesheet", "QD15"): BS_QD15,
           ("cashflow", "TT200"): CF_TT200, ("cashflow", "QD15"): CF_QD15}


# ----------------------------------------------------------------- OCR utils
def _png(page, dpi=300, clip=None):
    return page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csGRAY).tobytes("png")


def tess(png: bytes, lang="vie", psm=6, extra=(), tsv=False) -> str:
    cmd = [TESS, "stdin", "stdout", "-l", lang, "--psm", str(psm), *extra]
    if tsv:
        cmd.append("tsv")
    return subprocess.run(cmd, input=png, capture_output=True).stdout.decode("utf-8", "ignore")


def page_header(page) -> str:
    """Header band text. The text layer is used only if it reads as Vietnamese
    (legacy TCVN3/VNI fonts give unreadable text); the OCR of the top 35% is always added."""
    t = page.get_text("text")[:800]
    a = strip(t)
    usable = len(t.strip()) > 100 and re.search(r"bao cao|bang can doi|thuyet minh|cong ty", a)
    clip = pymupdf.Rect(0, 0, page.rect.width, page.rect.height * 0.35)
    ocr = tess(_png(page, 120, clip))
    return (t + "\n" + ocr) if usable else ocr


def classify_page(header: str) -> dict:
    a = strip(header)
    form = re.search(r"mau\s*(?:so\s*)?:?\s*b\s*~?\s*0?\s*([1239])\s*[a-z]?\s*[-~/ ]*\s*(?:dn|ctck|tctd)", a)
    by_form = {"1": "balancesheet", "2": "incomestatement", "3": "cashflow", "9": "notes"}.get(form.group(1)) if form else None
    kind = (by_form if by_form else
            "balancesheet" if ("can doi ke toan" in a or "tinh hinh tai chinh" in a) else
            "incomestatement" if "ket qua hoat dong kinh doanh" in a and "bao cao cua" not in a else
            "cashflow" if "luu chuyen tien" in a else
            "notes" if "thuyet minh" in a else "other")
    if not by_form and ("bao cao cua ban" in a or "y kien cua kiem toan" in a or "bao cao kiem toan" in a):
        kind = "other"
    scope = "separate" if re.search(r"\brieng\b|cong ty me", a) else "consolidated" if "hop nhat" in a else "not_printed"
    tmpl = "TT200" if re.search(r"200\s*/\s*2014|thong tu so 200|tt-btc", a) and "200" in a else \
           "QD15" if re.search(r"15\s*/\s*2006", a) else None
    return {"kind": kind, "scope_printed": scope, "template_printed": tmpl}


VALID_AMT = re.compile(r"^\(?\d{1,3}(\.\d{3})*\)?$")


def normalise_amount_text(s: str) -> str:
    s = s.strip().replace(" ", "").replace(",", ".")
    s = re.sub(r"\.{2,}", ".", s).strip(".-")
    return s


def parse_amount(s: str) -> float | None:
    """Parse a VND amount. Accepts only well-formed digit grouping; parentheses
    mean negative only when both are present (a lone ')' is usually a misread '1')."""
    t = normalise_amount_text(s)
    if t in ("", "-"):
        return None
    if t.startswith("(") ^ t.endswith(")"):
        return None
    if not VALID_AMT.match(t):
        return None
    v = float(re.sub(r"[^\d]", "", t))
    return -v if t.startswith("(") else v


@dataclass
class Row:
    y0: float
    y1: float
    words: list


def ocr_rows(page, dpi=300) -> tuple[list[Row], float]:
    tsv = tess(_png(page, dpi), psm=6, tsv=True)
    lines = [l.split("\t") for l in tsv.splitlines()[1:]]
    w = [dict(left=int(x[6]), top=int(x[7]), width=int(x[8]), height=int(x[9]), conf=float(x[10]), text=x[11],
              key=(x[2], x[3], x[4])) for x in lines if len(x) == 12 and x[11].strip()]
    rows: dict = {}
    for t in w:
        rows.setdefault(t["key"], []).append(t)
    out = [Row(min(t["top"] for t in ws), max(t["top"] + t["height"] for t in ws), sorted(ws, key=lambda t: t["left"]))
           for ws in rows.values()]
    return sorted(out, key=lambda r: r.y0), dpi / 72.0


def _code_token(t: str) -> str | None:
    t = t.strip()
    return t if re.fullmatch(r"\d{2,3}", t) else None


def find_layout(rows: list[Row], W: float) -> dict | None:
    """Column x-positions from the header row ('Mã số', 'Thuyết minh', two period headers)."""
    for i, r in enumerate(rows[:25]):
        txt = [strip(t["text"]).strip(".:,") for t in r.words]
        hit = next((k for k, a in enumerate(txt) if a in ("ma", "maso", "ma so", "code", "ms", "mso")
                    or (a.startswith("ma") and len(a) <= 5 and a not in ("mau",))), None)
        if hit is not None and r.words[hit]["left"] > 0.25 * W:
            ma = r.words[hit]
            th = next((t for t, a in zip(r.words, txt) if a.startswith("thuyet")), None)
            # period headers: tokens right of 'Mã' / 'Thuyết' on this row or the next two rows
            cand = [t for rr in rows[i:i + 3] for t in rr.words
                    if t["left"] > (th or ma)["left"] + 150 and re.search(r"\d{4}|nay|truoc|cuoi|dau", strip(t["text"]))]
            if len(cand) < 2:
                continue
            xs = sorted(t["left"] + t["width"] / 2 for t in cand)
            gap = int(np.argmax(np.diff(xs)))
            cur_c, pri_c = np.mean(xs[:gap + 1]), np.mean(xs[gap + 1:])
            note_l = th["left"] if th else ma["left"] + 110
            return {"code_l": ma["left"] - 30, "code_r": note_l - 8, "note_l": note_l,
                    "cur_l": note_l + 0.45 * (cur_c - note_l), "split": (cur_c + pri_c) / 2, "pri_r": W,
                    "header_y": rr.y1 if False else r.y1, "source": "header"}
    return cluster_layout(rows, W)


def cluster_layout(rows: list[Row], W: float) -> dict | None:
    """Fallback when no header row is recognised: the code column is the densest
    x-cluster of 2-3 digit tokens in the middle of the page; amount columns are the
    two x-clusters of grouped numbers to its right."""
    codes = [t["left"] for r in rows for t in r.words
             if re.fullmatch(r"\d{2,3}", t["text"].strip()) and 0.3 * W < t["left"] < 0.7 * W]
    amts = [t["left"] + t["width"] / 2 for r in rows for t in r.words
            if re.search(r"\d[.,]\d{3}[.,]\d{3}", t["text"]) and t["left"] > 0.4 * W]
    if len(codes) < 5 or len(amts) < 6:
        return None
    code_l = float(np.median(codes))
    xs = np.array(sorted(amts))
    gap = int(np.argmax(np.diff(xs)))
    cur_c, pri_c = np.median(xs[:gap + 1]), np.median(xs[gap + 1:])
    if pri_c - cur_c < 0.1 * W:
        return None
    note_l = code_l + 110
    return {"code_l": code_l - 30, "code_r": note_l - 8, "note_l": note_l,
            "cur_l": max(note_l + 40, cur_c - 0.17 * W), "split": (cur_c + pri_c) / 2, "pri_r": W,
            "header_y": min(r.y0 for r in rows) + 1, "source": "cluster"}


def _ocr_cell(page, scale, x0, x1, y0, y1, whitelist, dpi=400):
    clip = pymupdf.Rect(x0 / scale, y0 / scale, x1 / scale, y1 / scale)
    return tess(_png(page, dpi, clip), lang="eng", psm=7, extra=("-c", f"tessedit_char_whitelist={whitelist}")).strip()


def vote_cell(page, scale, x0, x1, y0, y1, page_tokens: str = "") -> dict:
    """Candidates: page-level 'vie' OCR tokens in the cell, cell OCR (vie), cell OCR
    (eng, numeric whitelist) at 300 and 400 dpi. Majority vote on parsed values;
    all candidates are kept for identity-based arbitration."""
    raws = [page_tokens,
            tess(_png(page, 300, pymupdf.Rect(x0 / scale, y0 / scale, x1 / scale, y1 / scale)), lang="vie", psm=7).strip(),
            _ocr_cell(page, scale, x0, x1, y0, y1, AMT_WHITELIST, dpi=300),
            _ocr_cell(page, scale, x0, x1, y0, y1, AMT_WHITELIST, dpi=400)]
    vals = [parse_amount(r) for r in raws]
    good = [v for v in vals if v is not None]
    if not good:
        blank = all(normalise_amount_text(r) in ("", "-") for r in raws)
        return {"raw": " | ".join(raws), "value": None, "agree": "blank" if blank else "unparsable", "cands": []}
    best = max(sorted(set(good)), key=good.count)
    return {"raw": " | ".join(raws), "value": best, "agree": f"{good.count(best)}/{len(raws)}",
            "cands": sorted(set(good))}


def extract_statement_page(page, kind: str, template: str, page_no: int) -> pd.DataFrame:
    """Return rows: code, label, current, prior (+ raw OCR strings and layout source)."""
    rows, scale = ocr_rows(page)
    W = page.rect.width * scale
    lay = find_layout(rows, W)
    if lay is None:
        return pd.DataFrame()
    out = []
    for r in rows:
        if r.y0 <= lay["header_y"]:
            continue
        in_code = [t for t in r.words if lay["code_l"] <= t["left"] < lay["code_r"]]
        in_amt = [t for t in r.words if t["left"] + t["width"] > lay["cur_l"] and re.search(r"\d", t["text"])]
        if not in_code or not in_amt:
            continue
        pad = 8
        y0, y1 = r.y0 - pad, r.y1 + pad
        code_raw = _ocr_cell(page, scale, lay["code_l"], lay["code_r"], y0, y1, "0123456789")
        label = " ".join(t["text"] for t in r.words if t["left"] + t["width"] < lay["code_l"] + 20)
        if not re.fullmatch(r"\d{2,3}", code_raw):
            code_raw = _ocr_cell(page, scale, lay["code_l"], lay["code_r"], y0, y1, "0123456789", dpi=300)
        tok = lambda a, b: "".join(t["text"] for t in r.words if a <= t["left"] + t["width"] / 2 < b)
        cur = vote_cell(page, scale, lay["cur_l"], lay["split"], y0, y1, tok(lay["cur_l"], lay["split"]))
        pri = vote_cell(page, scale, lay["split"], lay["pri_r"], y0, y1, tok(lay["split"], lay["pri_r"]))
        out.append({"page_number": page_no + 1, "code": code_raw if re.fullmatch(r"\d{2,3}", code_raw) else None,
                    "code_raw": code_raw, "original_item_label": label,
                    "current_raw": cur["raw"], "current": cur["value"], "current_agree": cur["agree"],
                    "current_cands": cur["cands"],
                    "prior_raw": pri["raw"], "prior": pri["value"], "prior_agree": pri["agree"],
                    "prior_cands": pri["cands"],
                    "layout": lay["source"], "y0_pt": y0 / scale, "y1_pt": y1 / scale})
    return pd.DataFrame(out)


def text_rows(page) -> list[str]:
    return [l for l in page.get_text("text").splitlines()]


def map_codes(df: pd.DataFrame, kind: str, template: str) -> pd.DataFrame:
    cmap = CODEMAP[(kind, template)]
    df = df.copy()
    df["canonical"] = df["code"].map(lambda c: cmap.get(c, (None,))[0])
    def label_ok(r):
        if pd.isna(r["canonical"]) or r["code"] not in cmap:
            return None
        kws = cmap[r["code"]][1]
        return any(k in strip(r["original_item_label"]) for k in kws)
    df["label_check"] = df.apply(label_ok, axis=1)
    return df


IDENTITIES = {
    "incomestatement": [("10", ["01", "-02"]), ("20", ["10|01", "-11"]), ("40", ["31", "-32"]),
                        ("50", ["30", "40"]), ("60", ["50", "-51", "-52"])],
    ("incomestatement", "TT200"): [("30", ["20", "21", "-22", "24", "-25", "-26"])],
    ("incomestatement", "QD15"): [("30", ["20", "21", "-22", "-24", "-25"])],
    "balancesheet": [("270", ["100", "200"]), ("440", ["300", "400"]), ("270", ["440"]),
                     ("300", ["310", "330"])],
    "cashflow": [("50", ["20", "30", "40"]), ("70", ["50", "60", "61"])],
}


def arbitrate(df: pd.DataFrame, kind: str, col: str, template: str | None = None) -> pd.DataFrame:
    """If an identity fails and exactly one involved cell has an alternative candidate
    that makes it hold, adopt that candidate and record the repair."""
    df = df.copy()
    df[f"{col}_repair"] = None
    for _ in range(3):
        vals = dict(zip(df["code"], df[col]))
        fails = [r for r in identity_checks(vals, kind, template) if r["status"] == "fail"]
        changed = False
        for f in fails:
            lhs = f["identity"].split("=")[0]
            codes = [lhs] + [c.lstrip("-") for c in re.split(r"\+", f["identity"].split("=")[1])]
            fixes = []
            for c in codes:
                idx = df.index[df["code"] == c]
                if len(idx) != 1:
                    continue
                for alt in df.at[idx[0], f"{col}_cands"] or []:
                    if alt == df.at[idx[0], col]:
                        continue
                    v2 = {**vals, c: alt}
                    chk = [r for r in identity_checks(v2, kind, template) if r["identity"] == f["identity"]]
                    if chk and chk[0]["status"] == "pass":
                        fixes.append((idx[0], alt))
            if len(fixes) == 1:
                i, alt = fixes[0]
                df.at[i, f"{col}_repair"] = f"{df.at[i, col]} -> {alt} via {f['identity']}"
                df.at[i, col] = alt
                changed = True
        if not changed:
            break
    return df


def identity_checks(vals: dict, kind: str, template: str | None = None) -> list[dict]:
    """Test the statement's arithmetic. '-x' = subtract x; costs may be printed either
    positive or in parentheses, so a subtraction passes under either convention
    (subtract the signed value, or subtract its absolute value). 'a|b' = a if printed
    else b. A line not printed counts as 0 for the test only (never in the data)."""
    res = []
    for lhs, terms in IDENTITIES[kind] + IDENTITIES.get((kind, template), []):
        resolved = []
        for t in terms:
            neg = t.startswith("-")
            opts = t.lstrip("-").split("|")
            code = next((o for o in opts if vals.get(o) is not None), opts[0])
            resolved.append(("-" if neg else "") + code)
        name = f"{lhs}={'+'.join(resolved)}"
        if vals.get(lhs) is None or not any(vals.get(r.lstrip("-")) is not None for r in resolved):
            res.append({"identity": name, "status": "not_testable"})
            continue
        def total(absolute):
            out = 0.0
            for r in resolved:
                v = vals.get(r.lstrip("-")) or 0.0
                out += (-(abs(v) if absolute else v)) if r.startswith("-") else v
            return out
        tol = max(2.0, 1e-6 * abs(vals[lhs]))
        ok = any(abs(vals[lhs] - total(a)) <= tol for a in (False, True))
        res.append({"identity": name, "status": "pass" if ok else "fail", "lhs": vals[lhs], "rhs": total(False)})
    return res
