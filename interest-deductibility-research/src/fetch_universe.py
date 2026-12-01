"""Research universe and company master data.

Universe = union of
  (1) TickerList for exchange-wide index codes (current constituents only - the SDK
      exposes no historical membership, so this list alone suffers survivorship bias);
  (2) configs/supplementary_tickers.csv: researcher-supplied historical tickers
      (delisted, renamed, merged), e.g. compiled from HOSE/HNX delisting notices.
      Columns: ticker, exchange_hist, status_hist, delisting_date, successor_ticker, source
Each ticker keeps the list(s) it came from so survivorship can be audited later.

Outputs: data/processed/universe.parquet, data/processed/company_master.parquet
"""
from __future__ import annotations

import pandas as pd

from src.authentication import get_client
from src.common import (CONFIG_DIR, PROCESSED, ProviderCaller, batch_key, chunks,
                        get_logger, load_yaml, now_utc, read_raw, RAW)

log = get_logger("fetch_universe")
DS = "company_master"

# canonical company-master variables vs what BasicInfor documents returning
# (docs 1.9: ticker, taxCode, organizationName, organizationShortName,
#  exchangeCode, sector, icbNameL1..L5). Mapping is applied by column name
# only if the column is present in the actual response.
BASICINFO_COLS = {
    "ticker": "ticker", "taxCode": "tax_id", "organizationName": "company_name",
    "organizationShortName": "company_short_name", "exchangeCode": "exchange",
    "sector": "sector", "icbNameL1": "icb_level_1", "icbNameL2": "icb_level_2",
    "icbNameL3": "icb_level_3", "icbNameL4": "icb_level_4", "icbNameL5": "icb_level_5",
    "icbCode": "icb_code",
}
NOT_IN_BASICINFO = ["established_date", "listing_date", "delisting_date", "listing_status",
                    "province", "parent_company", "fiscal_year_end", "employee_count"]


def fetch_ticker_lists(client, caller) -> pd.DataFrame:
    codes = load_yaml("data_source_config.yaml")["endpoints"]["ticker_list"]["candidate_universe_codes"]
    rows = []
    for code in codes:
        res = caller.call(DS, f"tickerlist_{code}", lambda c=code: client.TickerList(ticker=c),
                          request={"fn": "TickerList", "ticker": code})
        payload = res.payload
        if res.status == "skipped":
            payload = read_raw(RAW / DS / f"tickerlist_{code}.json.gz")["payload"]
        if isinstance(payload, list):
            rows += [{"ticker": str(t).upper(), "source_list": code} for t in payload]
        else:
            log.warning("TickerList(%s) returned %s", code, type(payload).__name__)
    return pd.DataFrame(rows)


def supplementary() -> pd.DataFrame:
    p = CONFIG_DIR / "supplementary_tickers.csv"
    if not p.exists():
        log.warning("no %s: universe excludes delisted firms (survivorship risk)", p.name)
        return pd.DataFrame(columns=["ticker", "source_list"])
    s = pd.read_csv(p, dtype=str)
    s["ticker"] = s["ticker"].str.upper().str.strip()
    s["source_list"] = "supplementary"
    return s


def main():
    client = get_client()
    caller = ProviderCaller(log)
    tl = pd.concat([fetch_ticker_lists(client, caller), supplementary()], ignore_index=True)
    uni = (tl.groupby("ticker")
             .agg(source_lists=("source_list", lambda s: "|".join(sorted(set(s)))))
             .reset_index())
    uni["in_current_lists"] = uni["source_lists"].str.contains("INDEX")
    uni["retrieved_at"] = now_utc()
    uni.to_parquet(PROCESSED / "universe.parquet", index=False)
    log.info("universe: %d tickers (%d only in supplementary list)",
             len(uni), int((~uni["in_current_lists"]).sum()))

    n = load_yaml("data_source_config.yaml")["throttle"]["tickers_per_call"]
    frames = []
    for b in chunks(sorted(uni["ticker"]), n):
        key = f"basicinfo_{batch_key(b)}"
        res = caller.call(DS, key, lambda b=b: client.BasicInfor(tickers=b).get(),
                          request={"fn": "BasicInfor", "tickers": b})
        blob = read_raw(RAW / DS / f"{key}.json.gz")
        p = blob["payload"]
        if isinstance(p, dict) and p.get("__dataframe__"):
            df = pd.DataFrame(p["records"])
            df["_raw_file"] = f"{DS}/{key}.json.gz"
            frames.append(df)
    if not frames:
        log.error("BasicInfor returned nothing")
        return
    raw = pd.concat(frames, ignore_index=True)
    present = {k: v for k, v in BASICINFO_COLS.items() if k in raw.columns}
    master = raw.rename(columns=present)
    unknown = [c for c in raw.columns if c not in BASICINFO_COLS and c != "_raw_file"]
    if unknown:
        log.info("BasicInfor extra columns kept verbatim: %s", unknown)
    master["firm_id"] = master["tax_id"].where(master.get("tax_id").notna(), "TICKER_" + master["ticker"]) \
        if "tax_id" in master else "TICKER_" + master["ticker"]
    master = master.merge(uni, on="ticker", how="right")
    for c in NOT_IN_BASICINFO:
        if c not in master:
            master[c] = pd.NA  # unavailable from SDK; see unavailable_fields.csv
    master["master_source"] = "FiinQuantX.BasicInfor (current snapshot)"
    master.to_parquet(PROCESSED / "company_master.parquet", index=False)
    log.info("company_master: %d rows, %d with BasicInfor", len(master),
             int(master["company_name"].notna().sum()) if "company_name" in master else 0)


def select_pilot(n: int = 80, seed: int = 20170501) -> pd.DataFrame:
    """Phase 3 sample: stratified by exchange x ICB level 1, fixed seed.
    Leverage cannot be stratified ex ante (no statements yet); leverage spread is
    reported ex post in the pilot QA. A few supplementary (possibly delisted)
    tickers are always included to test historical coverage."""
    from src.common import METADATA
    m = pd.read_parquet(PROCESSED / "company_master.parquet")
    m = m[m.get("company_name").notna()] if "company_name" in m else m
    strata = [c for c in ("exchange", "icb_level_1") if c in m]
    m["_stratum"] = m[strata].astype(str).agg("|".join, axis=1) if strata else "all"
    k = max(1, n // max(1, m["_stratum"].nunique()))
    pick = (m.groupby("_stratum", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), k), random_state=seed)))
    if len(pick) < n:
        rest = m.drop(pick.index)
        pick = pd.concat([pick, rest.sample(min(len(rest), n - len(pick)), random_state=seed)])
    sup = m[~m["in_current_lists"]].head(5) if "in_current_lists" in m else m.iloc[0:0]
    out = pd.concat([pick, sup]).drop_duplicates("ticker")
    cols = [c for c in ["ticker", "exchange", "icb_level_1", "source_lists"] if c in out]
    out[cols].assign(seed=seed).to_csv(METADATA / "pilot_sample.csv", index=False)
    log.info("pilot sample: %d firms across %d strata", len(out), out["_stratum"].nunique())
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-only", action="store_true", help="only (re)draw the pilot sample")
    ap.add_argument("--pilot-n", type=int, default=80)
    a = ap.parse_args()
    if not a.pilot_only:
        main()
    select_pilot(a.pilot_n)
