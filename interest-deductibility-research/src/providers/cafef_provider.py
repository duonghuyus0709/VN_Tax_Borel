"""CafeF provider: lists the original financial-statement documents that CafeF's
public company page ("Tài liệu" tab) links to, and downloads those static files.

Access method (verified 2026-12-01):
  * https://cafef.vn/robots.txt -> "User-agent: * / Allow: /"
  * the public page https://cafef.vn/du-lieu/{exchange}/{ticker}-tai-lieu.chn is
    rendered in a headless browser exactly as a visitor sees it; only the links
    present in the rendered page are used;
  * the linked files are static files on cafefnew.mediacdn.vn (CDN).
NOT used: CafeF's undocumented JSON back-end (apiweb.cafef.vn), which the page's
own JavaScript calls. CafeF publishes no terms of use (checked 2026-12-01; footer:
"© Copyright 2007 - 2026 - Công ty Cổ phần VCCorp"; data contact dulieu@cafef.vn).
The documents are issuers' own mandatory disclosures; CafeF's tabular data
(financial tables) are NOT scraped by this provider.
"""
from __future__ import annotations

import asyncio
import json
import re
import unicodedata

from src.common import now_utc
from src.providers.base_provider import BaseProvider, NotSupported, PoliteSession, log

EXCHANGES = ["hose", "hnx", "upcom"]
PAGE = "https://cafef.vn/du-lieu/{ex}/{t}-tai-lieu.chn"


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D").lower()


def parse_label(label: str) -> dict:
    """Classify a CafeF document row label. Pure text rules; unknown stays unknown."""
    a = _strip_accents(label)
    out = {"label": label}
    m = re.search(r"\b(Q[1-4]|CN|6T|6TH|BN)/(\d{4})\b", label, re.I)
    if m:
        out["period_code"], out["fiscal_year"] = m.group(1).upper(), int(m.group(2))
    else:
        y = re.findall(r"(?:nam|năm)\s+(\d{4})", a)
        out["period_code"], out["fiscal_year"] = None, int(y[-1]) if y else None
    q = re.search(r"quy\s*([1-4]|i{1,3}|iv)\b", a)
    roman = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
    if out.get("period_code", "") and out["period_code"].startswith("Q"):
        out["fiscal_quarter"] = int(out["period_code"][1])
    elif q:
        g = q.group(1)
        out["fiscal_quarter"] = int(g) if g.isdigit() else roman[g]
    else:
        out["fiscal_quarter"] = None
    if "6 thang" in a or "ban nien" in a or out.get("period_code") in ("6T", "6TH", "BN"):
        out["period_type"] = "semiannual"
    elif out["fiscal_quarter"]:
        out["period_type"] = "quarterly"
    elif out.get("period_code") == "CN" or re.search(r"\bnam \d{4}", a):
        out["period_type"] = "annual"
    else:
        out["period_type"] = "unknown"
    if "cong ty me" in a or "rieng" in a:
        out["statement_type"] = "separate"
    elif "hop nhat" in a:
        out["statement_type"] = "consolidated"
    else:
        out["statement_type"] = "unspecified"   # single-entity filer or label silent; NOT assumed separate
    if "soat xet" in a:
        out["audit_status"] = "reviewed"
    elif "kiem toan" in a:
        out["audit_status"] = "audited"
    else:
        out["audit_status"] = "not_stated"
    if "bao cao tai chinh" in a or "bctc" in a:
        out["document_type"] = "financial_statement"
    elif "thuong nien" in a:
        out["document_type"] = "annual_report"
    elif "cao bach" in a:
        out["document_type"] = "prospectus"
    elif "quan tri" in a:
        out["document_type"] = "governance_report"
    elif "nghi quyet" in a:
        out["document_type"] = "resolution"
    else:
        out["document_type"] = "other"
    out["restated"] = bool(re.search(r"dieu chinh|trinh bay lai|dinh chinh", a))
    return out


async def _render_rows(url: str) -> list[dict]:
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(user_agent="Mozilla/5.0 (compatible; interest-deductibility-research/0.2; academic)")
        resp = await pg.goto(url, wait_until="networkidle", timeout=90000)
        await pg.wait_for_timeout(1500)
        final = pg.url
        rows = await pg.eval_on_selector_all("a[href*='DuLieuDownload']", """els => els.map(a => {
            const tr = a.closest('tr') || a.closest('li') || a.parentElement.parentElement;
            return {row: (tr ? tr.innerText : '').replace(/\\s+/g,' ').trim(), href: a.href};
        })""")
        await b.close()
        return [{"final_url": final, "http_status": resp.status if resp else None, **r} for r in rows]


class CafefProvider(BaseProvider):
    name = "cafef"
    capabilities = {
        "get_financial_report_documents": {"status": "supported",
            "note": "links rendered on the public 'Tài liệu' page; files on CafeF CDN"},
        "get_annual_report_documents": {"status": "supported", "note": "same page, other sections"},
        "get_income_statement": {"status": "not_used",
            "note": "CafeF tables load from an undocumented JSON API; not used under project access rules"},
        "get_balance_sheet": {"status": "not_used", "note": "as above"},
        "get_cash_flow_statement": {"status": "not_used", "note": "as above"},
    }

    def __init__(self):
        super().__init__()
        self.http = PoliteSession(min_interval=4.0)

    def _listing_path(self, ticker):
        return self.ckpt_dir / f"listing_{ticker.upper()}.json"

    def list_documents(self, ticker: str, refresh: bool = False) -> list[dict]:
        t = ticker.upper()
        p = self._listing_path(t)
        if p.exists() and not refresh:
            return json.loads(p.read_text())["rows"]
        rows, used = [], None
        for ex in EXCHANGES:
            url = PAGE.format(ex=ex, t=t.lower())
            if not self.http.allowed(url):
                raise NotSupported(f"robots.txt disallows {url}")
            rows = asyncio.run(_render_rows(url))
            if rows:
                used = url
                break
        out = []
        for r in rows:
            meta = parse_label(r["row"])
            out.append({"ticker": t, "listing_url": used, "document_url": r["href"], **meta})
        p.write_text(json.dumps({"ticker": t, "retrieved_at": now_utc(), "listing_url": used,
                                 "n_rows": len(out), "rows": out}, ensure_ascii=False, indent=1))
        log.info("cafef listing %s: %d document links (%s)", t, len(out), used)
        return out

    def get_financial_report_documents(self, ticker, **kw):
        return [r for r in self.list_documents(ticker) if r["document_type"] == "financial_statement"]

    def get_annual_report_documents(self, ticker, **kw):
        return [r for r in self.list_documents(ticker) if r["document_type"] == "annual_report"]
