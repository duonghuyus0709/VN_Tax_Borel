"""HOSE public listing registers (hsx.vn, robots.txt: 'Disallow:' i.e. all allowed).

Pages rendered in a headless browser exactly as a visitor sees them, paginated by
clicking the visible 'Tiếp' (next) control with a pause between pages:
  /vi/quan-ly-niem-yet/co-phieu      currently listed shares
  /vi/quan-ly-niem-yet/niem-yet-moi  new listings
  /vi/quan-ly-niem-yet/huy-niem-yet  delistings (includes covered warrants)
"""
from __future__ import annotations

import asyncio
import json

import pandas as pd

from src.common import now_utc
from src.providers.base_provider import BaseProvider, PoliteSession, log

PAGES = {"listed": "https://www.hsx.vn/vi/quan-ly-niem-yet/co-phieu",
         "new_listing": "https://www.hsx.vn/vi/quan-ly-niem-yet/niem-yet-moi",
         "delisting": "https://www.hsx.vn/vi/quan-ly-niem-yet/huy-niem-yet"}


async def _crawl(url: str, max_pages: int, pause_ms: int) -> tuple[list[str], list[list[str]]]:
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(user_agent="Mozilla/5.0 (compatible; interest-deductibility-research/0.2; academic)")
        await pg.goto(url, wait_until="networkidle", timeout=90000)
        await pg.wait_for_timeout(2000)
        header, rows, seen_first = None, [], set()
        for _ in range(max_pages):
            data = await pg.eval_on_selector_all(
                "table tr", "els => els.map(e => Array.from(e.querySelectorAll('th,td')).map(c => c.innerText.trim()))")
            if not data:
                break
            if header is None:
                header = data[0]
            body = [r for r in data[1:] if r and len(r) == len(header)]
            key = tuple(body[0]) if body else None
            if key in seen_first:
                break
            seen_first.add(key)
            rows += body
            nxt = pg.get_by_text("Tiếp", exact=True)
            if await nxt.count() == 0:
                break
            try:
                await nxt.first.click()
            except Exception:
                break
            await pg.wait_for_timeout(pause_ms)
        await b.close()
        return header or [], rows


class HoseListingProvider(BaseProvider):
    name = "hose_listing"
    capabilities = {"get_company_universe": {"status": "supported",
                    "note": "current listed shares + new listings + delistings registers"}}

    def fetch(self, which: str, max_pages: int = 400, pause_ms: int = 2500) -> pd.DataFrame:
        url = PAGES[which]
        if not PoliteSession().allowed(url):
            raise RuntimeError(f"robots.txt disallows {url}")
        header, rows = asyncio.run(_crawl(url, max_pages, pause_ms))
        df = pd.DataFrame(rows, columns=header)
        df["register"], df["source_url"], df["retrieved_at"] = which, url, now_utc()
        (self.ckpt_dir / f"{which}.json").write_text(json.dumps({"header": header, "rows": rows}, ensure_ascii=False))
        log.info("HOSE %s: %d rows", which, len(df))
        return df
