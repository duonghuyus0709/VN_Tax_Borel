"""historical_company_universe.parquet and a minimal company_master from free sources.

Sources actually retrieved (2026-12-01):
  HOSE listed-shares register (current; listing dates), HOSE delisting register (recent only),
  VN500 CC BY 4.0 workbook (current VN500 constituents), the pilot list.
Coverage limits are recorded per row (`universe_sources`) and in the coverage note; the
historical universe is INCOMPLETE: HNX/UPCoM registers and pre-2026 delistings are not covered.
"""
from __future__ import annotations

import pandas as pd

from src.common import METADATA, PROCESSED, RAW, now_utc


def main():
    frames = []
    hl = RAW / "providers" / "hose_listing"
    if (hl / "listed.csv").exists():
        d = pd.read_csv(hl / "listed.csv", dtype=str)
        d = d[d["MÃ CK"].str.fullmatch(r"[A-Z0-9]{3}")]
        frames.append(pd.DataFrame({"ticker": d["MÃ CK"], "company_name": d["TÊN DN NIÊM YẾT"],
                                    "exchange": "HOSE", "listing_date": pd.to_datetime(d["NGÀY NIÊM YẾT"], dayfirst=True, errors="coerce"),
                                    "delisting_date": pd.NaT, "listing_status": "listed (HOSE register 2026-12-01)",
                                    "source": "hsx.vn listed register"}))
    if (hl / "delisting.csv").exists():
        d = pd.read_csv(hl / "delisting.csv", dtype=str)
        d = d[d["MÃ CK"].str.fullmatch(r"[A-Z0-9]{3}")]
        frames.append(pd.DataFrame({"ticker": d["MÃ CK"], "company_name": d["TÊN CÔNG TY"], "exchange": "HOSE",
                                    "listing_date": pd.NaT,
                                    "delisting_date": pd.to_datetime(d["NGÀY HỦY NIÊM YẾT"], dayfirst=True, errors="coerce"),
                                    "listing_status": "delisted from HOSE", "source": "hsx.vn delisting register"}))
    vn = RAW / "thebulltrust" / "VN500_Full_Database.xlsx"
    if vn.exists():
        t = pd.read_excel(vn, sheet_name="Giá_Cổ_Phiếu_Năm", usecols=["Ticker"])["Ticker"].astype(str)
        frames.append(pd.DataFrame({"ticker": t, "company_name": None, "exchange": None, "listing_date": pd.NaT,
                                    "delisting_date": pd.NaT, "listing_status": "VN500 constituent (current)",
                                    "source": "data.thebulltrust.com VN500 (CC BY 4.0)"}))
    p = pd.read_csv(METADATA / "pilot_free.csv", dtype=str)
    frames.append(pd.DataFrame({"ticker": p["ticker"], "company_name": None, "exchange": None, "listing_date": pd.NaT,
                                "delisting_date": pd.NaT, "listing_status": None, "source": "pilot list"}))
    u = pd.concat(frames, ignore_index=True)
    lg = METADATA / "extraction_log.csv"
    if lg.exists():   # issuer name as printed in the firm's own statements (mode across documents)
        l = pd.read_csv(lg)
        if "issuer_name_printed" in l:
            nm = l.dropna(subset=["issuer_name_printed"]).groupby("ticker")["issuer_name_printed"].agg(
                lambda s: s.value_counts().index[0])
            u["issuer_name_printed"] = u["ticker"].map(nm)
    agg = u.groupby("ticker").agg(
        company_name=("company_name", lambda s: next((x for x in s if isinstance(x, str)), None)),
        exchange=("exchange", lambda s: next((x for x in s if isinstance(x, str)), None)),
        listing_date=("listing_date", "min"), delisting_date=("delisting_date", "max"),
        listing_status=("listing_status", lambda s: "; ".join(sorted({x for x in s if isinstance(x, str)}))),
        universe_sources=("source", lambda s: "|".join(sorted(set(s)))),
        issuer_name_printed=("issuer_name_printed", "first") if "issuer_name_printed" in u else ("source", lambda s: None),
    ).reset_index()
    agg["firm_id"] = "TICKER_" + agg["ticker"]    # tax ID not available from free sources retrieved so far
    agg["retrieved_at"] = now_utc()
    agg["coverage_note"] = ("INCOMPLETE historical universe: HNX/UPCoM registers and delistings before 2026 "
                            "not retrieved; survivorship bias not ruled out")
    agg.to_parquet(PROCESSED / "historical_company_universe.parquet", index=False)
    master = agg.rename(columns={"listing_status": "listing_status"})
    master["company_name"] = master["company_name"].fillna(master["issuer_name_printed"])
    master.to_parquet(PROCESSED / "company_master.parquet", index=False)
    u2 = agg[["ticker"]].assign(in_current_lists=agg["universe_sources"].str.contains("listed register|VN500"),
                                source_lists=agg["universe_sources"])
    u2.to_parquet(PROCESSED / "universe.parquet", index=False)
    sup = agg[agg["delisting_date"].notna()][["ticker", "company_name", "delisting_date", "universe_sources"]]
    sup.assign(exchange_hist="HOSE", status_hist="delisted", successor_ticker=None,
               source="hsx.vn delisting register").to_csv(
        RAW.parents[1] / "configs" / "supplementary_tickers.csv", index=False)
    print(f"universe: {len(agg)} tickers; delisted recorded: {len(sup)}")


if __name__ == "__main__":
    main()
