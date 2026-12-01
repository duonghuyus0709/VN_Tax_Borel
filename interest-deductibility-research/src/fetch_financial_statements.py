"""Phase 3/5: financial statements (separate & consolidated, annual & quarterly).

One provider call = (statement, type, frequency, year, audited filter, ticker batch).
Calls are checkpointed individually, so the script can be interrupted and rerun.
Separate and consolidated statements are stored in different datasets and are
never merged into one observation.

Examples
    python -m src.fetch_financial_statements --pilot                 # Phase 3 sample
    python -m src.fetch_financial_statements --freq annual --type separate
    python -m src.fetch_financial_statements --freq quarterly --type consolidated --years 2014 2024
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.authentication import get_client
from src.common import METADATA, PROCESSED, ProviderCaller, batch_key, chunks, get_logger, load_yaml

log = get_logger("fetch_financial_statements")
STATEMENTS = ["balancesheet", "incomestatement", "cashflow"]


def load_tickers(pilot: bool, explicit: list[str] | None) -> list[str]:
    if explicit:
        return sorted({t.upper() for t in explicit})
    if pilot:
        return pd.read_csv(METADATA / "pilot_sample.csv")["ticker"].tolist()
    return sorted(pd.read_parquet(PROCESSED / "universe.parquet")["ticker"])


def audited_arg(a: str):
    return {"none": None, "true": True, "false": False}[a]


def run(freq: str, typ: str, years: list[int], tickers: list[str], audited: str,
        statements=STATEMENTS) -> dict:
    client = get_client()
    fa = client.FundamentalAnalysis()
    if not hasattr(fa, "get_financial_statement"):
        raise RuntimeError(
            "Installed FiinQuantX runtime has no FundamentalAnalysis.get_financial_statement "
            "(declared in the .pyi stub and docs). Ask FiinGroup support which SDK build "
            "exposes financial statements for this account; private endpoints are not used.")
    caller = ProviderCaller(log)
    n = load_yaml("data_source_config.yaml")["throttle"]["tickers_per_call"]
    ds = f"{freq}_{typ}"
    stats: dict[str, int] = {}
    for st in statements:
        for y in years:
            for b in chunks(tickers, n):
                req = dict(tickers=b, statement=st, years=[y], type=typ)
                if audited != "none":
                    req["audited"] = audited_arg(audited)
                if freq == "quarterly":
                    req["quarters"] = [1, 2, 3, 4]
                key = f"{st}_{y}_aud-{audited}_{batch_key(b)}"
                res = caller.call(ds, key, lambda r=req: fa.get_financial_statement(**r),
                                  request={"fn": "get_financial_statement", **req})
                stats[res.status] = stats.get(res.status, 0) + 1
                if res.status in ("auth_error", "permission_denied"):
                    log.error("stopping: %s on %s/%s. Check account permissions.", res.status, ds, key)
                    return stats
    log.info("%s done: %s", ds, stats)
    return stats


def main():
    rc = load_yaml("research_config.yaml")["study"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", choices=["annual", "quarterly"], nargs="+", default=["annual", "quarterly"])
    ap.add_argument("--type", choices=["separate", "consolidated"], nargs="+",
                    default=["separate", "consolidated"])
    ap.add_argument("--years", type=int, nargs=2)
    ap.add_argument("--audited", choices=["none", "true", "false"], default="none",
                    help="'none' lets the provider return its default version; set after discovery")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--tickers", nargs="*")
    a = ap.parse_args()
    tickers = load_tickers(a.pilot, a.tickers)
    for freq in a.freq:
        lo, hi = a.years or rc["annual_years" if freq == "annual" else "quarterly_years"]
        for typ in a.type:
            run(freq, typ, list(range(lo, hi + 1)), tickers, a.audited)


if __name__ == "__main__":
    main()
