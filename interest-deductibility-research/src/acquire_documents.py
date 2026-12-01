"""Document acquisition driver (free sources).

    python -m src.acquire_documents --tickers HPG FPT ... --kind annual_separate
    python -m src.acquire_documents --tickers-file data/metadata/pilot_free.csv --kind annual_consolidated --years 2016 2019

Selection is by listing labels only (never by any outcome). Order: priority years
first (2016, 2018, 2019, 2020, 2023, 2024, 2025), then the remaining years.
Checkpointing: a URL already in document_manifest.csv is skipped.
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.common import get_logger
from src.providers.cafef_provider import CafefProvider
from src.providers.public_pdf_provider import PublicPdfProvider

log = get_logger("acquire_documents")
PRIORITY = [2016, 2018, 2019, 2020, 2023, 2024, 2025]
KINDS = {
    "annual_separate": dict(period_type="annual", statement_type=["separate", "unspecified"]),
    "annual_consolidated": dict(period_type="annual", statement_type=["consolidated"]),
    "quarterly_separate": dict(period_type="quarterly", statement_type=["separate", "unspecified"]),
    "quarterly_consolidated": dict(period_type="quarterly", statement_type=["consolidated"]),
}


def select(rows: list[dict], kind: str, years: list[int]) -> pd.DataFrame:
    k = KINDS[kind]
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d = d[(d["document_type"] == "financial_statement") & (d["period_type"] == k["period_type"]) &
          d["statement_type"].isin(k["statement_type"]) & d["fiscal_year"].isin(years)]
    if k["period_type"] == "annual":
        # prefer rows labelled audited; keep unaudited only if no audited row exists for that year/type
        has_aud = d.groupby(["ticker", "fiscal_year", "statement_type"])["audit_status"].transform(
            lambda s: (s == "audited").any())
        d = d[(d["audit_status"] == "audited") | ~has_aud]
    d = d.drop_duplicates("document_url")
    d["_prio"] = d["fiscal_year"].map(lambda y: PRIORITY.index(y) if y in PRIORITY else 100 + (2030 - y))
    return d.sort_values(["_prio", "ticker"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--tickers-file")
    ap.add_argument("--kind", choices=list(KINDS), default="annual_separate")
    ap.add_argument("--years", type=int, nargs="*", default=list(range(2013, 2026)))
    ap.add_argument("--latest-quarter-only", action="store_true")
    a = ap.parse_args()
    tickers = a.tickers or pd.read_csv(a.tickers_file)["ticker"].tolist()
    cp, dl = CafefProvider(), PublicPdfProvider()
    todo = []
    for t in tickers:
        try:
            todo.append(select(cp.list_documents(t), a.kind, a.years))
        except Exception as e:
            log.error("listing failed for %s: %s", t, e)
    todo = pd.concat(todo, ignore_index=True) if todo else pd.DataFrame()
    if a.latest_quarter_only and len(todo):
        todo["_q"] = todo["fiscal_year"] * 10 + todo["fiscal_quarter"].fillna(0)
        todo = todo[todo["_q"] == todo.groupby("ticker")["_q"].transform("max")]
    log.info("%s: %d documents selected for %d tickers", a.kind, len(todo), len(tickers))
    n_ok = 0
    for _, r in todo.iterrows():
        row = dl.download(r.to_dict(), "cafef")
        n_ok += row is not None
    log.info("%s: %d new documents downloaded", a.kind, n_ok)


if __name__ == "__main__":
    main()
