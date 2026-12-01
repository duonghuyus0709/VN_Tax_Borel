"""HNX public registers (hnx.vn; no robots.txt - 404 - i.e. no stated restriction).

Pages rendered in a headless browser; a visible tab is clicked, the table read, and
pagination followed through visible controls with a pause between pages.
  HNX:   /vi-vn/co-phieu-etfs/chung-khoan-ny-moi.html   tabs ĐANG NIÊM YẾT / NIÊM YẾT MỚI / HỦY NIÊM YẾT
  UPCoM: /vi-vn/co-phieu-etfs/chung-khoan-uc-canh-bao-ndt.html  tabs ĐANG ĐKGD / ĐKGD MỚI / HỦY ĐKGD
"""
from __future__ import annotations

import asyncio
import json

import pandas as pd

from src.common import now_utc
from src.providers.base_provider import BaseProvider, log

BASE = "https://hnx.vn/vi-vn"
# tab -> own URL (taken from the page's tab links, 2026-12-01)
REGISTERS = {("HNX", "listed"): "/cophieu-etfs/chung-khoan-ny.html",
             ("HNX", "new_listing"): "/co-phieu-etfs/chung-khoan-ny-moi.html",
             ("HNX", "delisted"): "/co-phieu-etfs/chung-khoan-ny-huy.html",
             ("UPCOM", "registered"): "/cophieu-etfs/chung-khoan-uc.html",
             ("UPCOM", "deregistered"): "/co-phieu-etfs/chung-khoan-uc-huy-dkgd.html"}


async def _crawl(url: str, max_pages: int, pause_ms: int):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(user_agent="Mozilla/5.0 (compatible; interest-deductibility-research/0.2; academic)")
        await pg.goto(url, wait_until="networkidle", timeout=90000)
        await pg.wait_for_timeout(2500)
        sel = pg.locator("#divNumberRecordOnPage")
        if await sel.count():
            await sel.first.select_option("50")      # visible page-size control
            await pg.wait_for_timeout(pause_ms)
        total = await pg.locator("#d_total_rec").first.inner_text() if await pg.locator("#d_total_rec").count() else ""
        header, rows, seen = None, [], set()
        for pno in range(1, max_pages + 1):
            data = await pg.eval_on_selector_all(
                "table tr", "els => els.map(e => Array.from(e.querySelectorAll('th,td')).map(c => c.innerText.trim()))")
            data = [d for d in data if d]
            if not data:
                break
            if header is None:
                header = data[0]
            body = [r for r in data[1:] if len(r) == len(header)]
            key = tuple(body[0]) if body else None
            if key is None or key in seen:
                break
            seen.add(key)
            rows += body
            # click the visible page-number control for the next page (falls back to '>')
            nxt = pg.locator(f"li[onclick='page({pno + 1})'], li[onclick=\"page('{pno + 1}')\"]")
            if await nxt.count() == 0:
                nxt = pg.locator("span#next")
                if await nxt.count() == 0:
                    break
            await nxt.first.click()
            await pg.wait_for_timeout(pause_ms)
        await b.close()
        return header or [], rows, total


class HnxListingProvider(BaseProvider):
    name = "hnx_listing"
    capabilities = {"get_company_universe": {"status": "supported", "note": "HNX listing / UPCoM registration registers incl. delistings"}}

    def fetch(self, market: str, register: str, max_pages: int = 100, pause_ms: int = 3000) -> pd.DataFrame:
        url = BASE + REGISTERS[(market, register)]
        header, rows, total = asyncio.run(_crawl(url, max_pages, pause_ms))
        df = pd.DataFrame(rows, columns=header) if header else pd.DataFrame()
        df["market"], df["register"], df["source_url"], df["retrieved_at"] = market, register, url, now_utc()
        df["register_total_stated"] = total
        (self.ckpt_dir / f"{market}_{register}.json").write_text(
            json.dumps({"header": header, "rows": rows, "total": total}, ensure_ascii=False))
        log.info("HNX %s / %s: %d rows (%s)", market, register, len(df), total)
        return df
