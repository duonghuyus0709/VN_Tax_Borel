"""Phase 1-2: authentication, SDK introspection and small-scale capability probes.

Writes data/metadata/api_capability_report.json. Every statement in that report
is derived from (a) runtime introspection of the installed SDK or (b) an actual
API response saved under data/raw/_discovery/. Nothing is assumed from the docs.

    python -m src.discover_api            # requires credentials
    python -m src.discover_api --offline  # introspection only
"""
from __future__ import annotations

import argparse
import inspect
import json
from typing import Any

import pandas as pd

from src.common import METADATA, ProviderCaller, get_logger, now_utc, sdk_version

log = get_logger("discover_api")
DS = "_discovery"

PROBE_TICKERS = ["HPG", "VNM", "FPT"]          # large, long-listed, different industries
# Candidates whose HOSE listing ended or moved during the sample. Their status is
# NOT asserted here; the probe only records whether the SDK still returns data.
PROBE_POSSIBLY_DELISTED = ["ROS", "FLC"]


def _sig(o) -> str:
    try:
        return str(inspect.signature(o))
    except Exception as e:
        return f"<unavailable: {e}>"


def introspect(client=None) -> dict:
    import FiinQuantX
    from FiinQuantX import FiinSession
    out = {"sdk_version": sdk_version(),
           "package_exports": sorted(x for x in dir(FiinQuantX) if not x.startswith("_")),
           "session_methods": {m: _sig(getattr(FiinSession, m))
                               for m in dir(FiinSession) if not m.startswith("_")},
           "source_obfuscated": True,
           "note": "Module bodies are zlib/base64 exec-obfuscated; signatures come from "
                   "runtime inspect and the shipped .pyi stubs."}
    if client is not None:
        try:
            fa = client.FundamentalAnalysis()
            out["FundamentalAnalysis_runtime"] = {m: _sig(getattr(fa, m))
                                                  for m in dir(fa) if not m.startswith("_")}
        except Exception as e:
            out["FundamentalAnalysis_runtime"] = f"error: {e}"
    return out


def flatten(obj: Any, prefix: str = "", out: dict | None = None, max_list: int = 0) -> dict:
    """Flatten nested dicts to dotted paths. Lists of scalars are kept as values;
    lists of dicts are indexed (rare in statements; recorded explicitly)."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, max_list)
    elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}[{i}]", out, max_list)
    else:
        out[prefix] = obj
    return out


def describe(payload: Any) -> dict:
    d: dict[str, Any] = {"python_type": type(payload).__name__}
    if isinstance(payload, pd.DataFrame):
        d.update(rows=len(payload), columns=list(map(str, payload.columns)),
                 dtypes={str(k): str(v) for k, v in payload.dtypes.items()})
        if len(payload):
            d["head"] = json.loads(payload.head(3).to_json(orient="records", date_format="iso"))
        return d
    if isinstance(payload, list):
        d["length"] = len(payload)
        if payload:
            first = payload[0]
            d["element_type"] = type(first).__name__
            if isinstance(first, dict):
                flat = flatten(first)
                d["top_level_keys"] = list(first.keys())
                d["n_flat_paths_first_record"] = len(flat)
                d["scalar_top_level"] = {k: v for k, v in first.items()
                                         if not isinstance(v, (dict, list))}
                d["sample_paths"] = list(flat)[:40]
            else:
                d["sample"] = payload[:20]
        return d
    if isinstance(payload, dict):
        d["keys"] = list(payload)[:50]
        return d
    d["repr"] = repr(payload)[:500]
    return d


def probes(client) -> list[tuple[str, dict, Any]]:
    fa = client.FundamentalAnalysis()
    years_all = list(range(2010, 2026))
    p: list[tuple[str, dict, Any]] = []

    for code in ["VNINDEX", "HNXINDEX", "UPCOMINDEX", "VN30"]:
        p.append((f"tickerlist_{code}", {"fn": "TickerList", "ticker": code},
                  lambda c=code: client.TickerList(ticker=c)))
    tick = PROBE_TICKERS + PROBE_POSSIBLY_DELISTED
    p.append(("basicinfo", {"fn": "BasicInfor", "tickers": tick},
              lambda: client.BasicInfor(tickers=tick).get()))

    for typ in ["separate", "consolidated"]:
        req = dict(tickers=PROBE_TICKERS, statement="full", years=years_all, type=typ)
        p.append((f"fs_full_annual_{typ}", {"fn": "get_financial_statement", **req},
                  lambda r=req: fa.get_financial_statement(**r)))
        reqq = dict(tickers=PROBE_TICKERS, statement="incomestatement",
                    years=[2014, 2016, 2019, 2024], quarters=[1, 2, 3, 4], type=typ)
        p.append((f"fs_is_quarterly_{typ}", {"fn": "get_financial_statement", **reqq},
                  lambda r=reqq: fa.get_financial_statement(**r)))
        reqc = dict(tickers=PROBE_TICKERS, statement="cashflow",
                    years=[2016, 2019], quarters=[1, 2, 3, 4], type=typ)
        p.append((f"fs_cf_quarterly_{typ}", {"fn": "get_financial_statement", **reqc},
                  lambda r=reqc: fa.get_financial_statement(**r)))
        for aud in [True, False]:
            reqa = dict(tickers=PROBE_TICKERS, statement="incomestatement",
                        years=[2016, 2019], type=typ, audited=aud)
            p.append((f"fs_is_audited{aud}_{typ}", {"fn": "get_financial_statement", **reqa},
                      lambda r=reqa: fa.get_financial_statement(**r)))
        reqr = dict(tickers=PROBE_TICKERS, years=[2013, 2016, 2019, 2024], type=typ)
        p.append((f"ratios_annual_{typ}", {"fn": "get_ratios", **reqr},
                  lambda r=reqr: fa.get_ratios(**r)))

    reqd = dict(tickers=PROBE_POSSIBLY_DELISTED, statement="incomestatement",
                years=[2016, 2019, 2023], type="consolidated")
    p.append(("fs_possibly_delisted", {"fn": "get_financial_statement", **reqd},
              lambda r=reqd: fa.get_financial_statement(**r)))

    for adj in [True, False]:
        reqt = dict(realtime=False, tickers=["HPG"], fields=["open", "high", "low", "close", "volume", "value"],
                    adjusted=adj, by="1d", from_date="2005-01-01", to_date="2013-03-31")
        p.append((f"trading_daily_adj{adj}", {"fn": "Fetch_Trading_Data", **reqt},
                  lambda r=reqt: client.Fetch_Trading_Data(**r).get_data()))
    reqt2 = dict(realtime=False, tickers=PROBE_POSSIBLY_DELISTED, fields=["close", "volume"],
                 adjusted=False, by="1d", from_date="2016-01-01", to_date="2024-12-31")
    p.append(("trading_daily_possibly_delisted", {"fn": "Fetch_Trading_Data", **reqt2},
              lambda r=reqt2: client.Fetch_Trading_Data(**r).get_data()))
    return p


def main(offline: bool = False) -> dict:
    report: dict[str, Any] = {"generated_at": now_utc(), "phase": "1-2 discovery"}
    client = None
    active = None
    if not offline:
        from src.authentication import check, get_client
        auth = check()
        report["authentication"] = auth
        if auth["login_ok"]:
            client = get_client(require_active=False)
            active = auth.get("entitlement", {}).get("service_active")
    report["sdk"] = introspect(client)
    if client is not None:
        fa = client.FundamentalAnalysis()
        report["sdk"]["runtime_method_check"] = {
            "FundamentalAnalysis.get_financial_statement": hasattr(fa, "get_financial_statement"),
            "FundamentalAnalysis.get_ratios": hasattr(fa, "get_ratios"),
            "note": "The shipped .pyi stub and docs declare get_financial_statement; the runtime "
                    "object of v0.1.73 may not expose it."}
    report["probes"] = {}
    if client is not None:
        caller = ProviderCaller(log)
        plist = probes(client)
        if active is False:
            # Service expired: one probe per endpoint family documents the denial;
            # the rest would only repeat it.
            keep = {"tickerlist_VNINDEX", "basicinfo", "ratios_annual_consolidated",
                    "trading_daily_adjTrue", "fs_full_annual_separate"}
            plist = [x for x in plist if x[0] in keep]
            report["probe_scope"] = "minimal: service expired per token end_date"
        for key, req, fn in plist:
            res = caller.call(DS, key, fn, request=req, force=True)
            entry = {"request": req, "status": res.status, "http_status": res.http_status,
                     "error": res.error, "attempts": res.attempts}
            if res.payload is not None:
                entry["response"] = describe(res.payload)
            report["probes"][key] = entry
    out = METADATA / "api_capability_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("wrote %s", out)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    main(ap.parse_args().offline)
