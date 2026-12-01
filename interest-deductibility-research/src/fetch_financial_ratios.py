"""Provider-computed ratios (EBITDA, EBIT, ROA, ROE, D/E, coverage, EV, ...).

Used ONLY to cross-check ratios rebuilt from raw line items. Vendor EBITDA is
never used as the tax-law EBITDA denominator.

    python -m src.fetch_financial_ratios [--pilot] [--type separate consolidated]
"""
from __future__ import annotations

import argparse

from src.authentication import get_client
from src.common import ProviderCaller, batch_key, chunks, get_logger, load_yaml
from src.fetch_financial_statements import load_tickers

log = get_logger("fetch_financial_ratios")


def main():
    rc = load_yaml("research_config.yaml")["study"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--type", nargs="+", default=["consolidated", "separate"])
    ap.add_argument("--quarterly", action="store_true")
    a = ap.parse_args()
    tickers = load_tickers(a.pilot, a.tickers)
    client = get_client()
    fa = client.FundamentalAnalysis()
    caller = ProviderCaller(log)
    n = load_yaml("data_source_config.yaml")["throttle"]["tickers_per_call"]
    lo, hi = rc["annual_years"]
    for typ in a.type:
        for y in range(lo, hi + 1):
            for b in chunks(tickers, n):
                req = dict(tickers=b, years=[y], type=typ)
                if a.quarterly:
                    req["quarters"] = [1, 2, 3, 4]
                key = f"ratios_{typ}_{'q' if a.quarterly else 'a'}_{y}_{batch_key(b)}"
                res = caller.call("financial_ratios", key, lambda r=req: fa.get_ratios(**r),
                                  request={"fn": "get_ratios", **req})
                if res.status in ("auth_error", "permission_denied"):
                    log.error("stopping on %s", res.status)
                    return


if __name__ == "__main__":
    main()
