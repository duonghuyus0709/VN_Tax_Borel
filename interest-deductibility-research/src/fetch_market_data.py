"""Daily EOD prices (adjusted and unadjusted) -> month-end and fiscal-year-end panels.

The SDK's `by` accepts 1m..1d only (stub v0.1.73), so daily bars are fetched and
resampled locally; the month-end row is the last trading day of the month.
Shares outstanding / market cap are not in Fetch_Trading_Data's documented
fields; they are taken from the ratio endpoint if discovery confirms them there,
otherwise reported as unavailable (never back-filled from current values).

    python -m src.fetch_market_data [--pilot]
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.authentication import get_client
from src.common import PROCESSED, RAW, ProviderCaller, batch_key, chunks, get_logger, load_yaml, read_raw
from src.fetch_financial_statements import load_tickers
from src.fs_parse import payload_records

log = get_logger("fetch_market_data")
DS = "market"
FIELDS = ["open", "high", "low", "close", "volume", "value"]


def fetch(tickers, start, end, caller, client):
    for adj in (False, True):
        for b in chunks(tickers, 5):          # daily history is large: small batches
            for y in range(int(start[:4]), int(end[:4]) + 1):
                req = dict(realtime=False, tickers=b, fields=FIELDS, adjusted=adj, by="1d",
                           from_date=f"{y}-01-01", to_date=f"{y}-12-31")
                key = f"daily_adj{adj}_{y}_{batch_key(b)}"
                res = caller.call(DS, key,
                                  lambda r=req: client.Fetch_Trading_Data(**r).get_data(),
                                  request={"fn": "Fetch_Trading_Data", **req})
                if res.status in ("auth_error", "permission_denied"):
                    log.error("stopping on %s", res.status)
                    return


def assemble() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / DS).glob("daily_*.json.gz")):
        blob = read_raw(f)
        if blob["meta"]["status"] != "ok":
            continue
        df = pd.DataFrame(payload_records(blob["payload"]))
        if df.empty:
            continue
        df["adjusted"] = blob["meta"]["request"]["adjusted"]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d = d.drop_duplicates(["ticker", "timestamp", "adjusted"])
    d.to_parquet(PROCESSED / "market_daily.parquet", index=False)
    d["month"] = d["timestamp"].dt.to_period("M")
    last = d.sort_values("timestamp").groupby(["ticker", "month", "adjusted"]).tail(1)
    agg = d.groupby(["ticker", "month", "adjusted"]).agg(
        trading_volume=("volume", "sum"), trading_value=("value", "sum"),
        trading_days=("timestamp", "nunique")).reset_index()
    m = last[["ticker", "month", "adjusted", "timestamp", "close"]].merge(agg, on=["ticker", "month", "adjusted"])
    wide = m.pivot_table(index=["ticker", "month"], columns="adjusted",
                         values=["close", "timestamp", "trading_volume", "trading_value", "trading_days"],
                         aggfunc="first")
    wide.columns = [f"{a}_{'adj' if b else 'unadj'}" for a, b in wide.columns]
    wide = wide.reset_index().rename(columns={
        "close_unadj": "close_price", "close_adj": "adjusted_close_price",
        "timestamp_unadj": "last_trade_date", "trading_volume_unadj": "trading_volume",
        "trading_value_unadj": "trading_value", "trading_days_unadj": "trading_days"})
    wide["month"] = wide["month"].astype(str)
    keep = [c for c in ["ticker", "month", "last_trade_date", "close_price", "adjusted_close_price",
                        "trading_volume", "trading_value", "trading_days"] if c in wide]
    out = wide[keep]
    out.to_parquet(PROCESSED / "market_monthly.parquet", index=False)
    log.info("market_monthly: %d ticker-months, %d tickers", len(out), out["ticker"].nunique())
    return out


def main():
    rc = load_yaml("research_config.yaml")["study"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    if not a.assemble_only:
        fetch(load_tickers(a.pilot, a.tickers), rc["market_start"], rc["market_end"],
              ProviderCaller(log), get_client())
    assemble()


if __name__ == "__main__":
    main()
