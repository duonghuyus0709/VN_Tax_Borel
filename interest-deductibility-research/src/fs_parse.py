"""Parsing of FiinQuantX financial-statement / ratio payloads into a long table.

The SDK returns `list[dict]` whose exact nesting is discovered at runtime (the
module source is obfuscated). This parser makes no assumption beyond:
  * scalar values whose (normalised) key is in ID_KEYS are record metadata;
  * every other numeric leaf is a line item, identified by its full dotted path.
The full path is the provider field identifier recorded in the mapping, so no
field name is invented: it is literally the key chain returned by the API.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

import pandas as pd

ID_KEYS = {
    "ticker", "organcode", "organ_code", "symbol", "code",
    "year", "yearreport", "year_report", "fiscalyear", "fiscal_year",
    "quarter", "quarterreport", "lengthreport", "length_report", "period", "periodtype",
    "type", "reporttype", "report_type", "statementtype", "consolidated", "isconsolidated",
    "audited", "isaudited", "auditstatus", "audit_status", "auditedstatus",
    "unit", "currency", "reportdate", "report_date", "publicdate", "public_date",
    "updatedate", "update_date", "createdate", "comtypecode", "company_type", "icbcode",
    "statement", "version", "reportversion", "isrestated", "restated", "adjusted",
}


def norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(k).lower())


_ID_NORM = {norm_key(k) for k in ID_KEYS}


def snake(path: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", path)
    return s.lower()


def _is_number(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return False


def _walk(obj: Any, prefix: str, meta: dict, items: dict, depth: int) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if not isinstance(v, (dict, list)) and norm_key(k) in _ID_NORM and depth <= 1:
                meta[p] = v
            else:
                _walk(v, p, meta, items, depth + 1)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj):
            for i, x in enumerate(obj):
                _walk(x, f"{prefix}[{i}]", meta, items, depth + 1)
        else:
            items[prefix] = obj  # list of scalars: kept verbatim, flagged non-numeric
    else:
        items[prefix] = obj


def split_record(rec: dict) -> tuple[dict, dict]:
    meta: dict = {}
    items: dict = {}
    _walk(rec, "", meta, items, 0)
    return meta, items


def payload_records(payload: Any) -> list[dict]:
    """Return provider records from a stored payload (list or serialised DataFrame)."""
    if payload is None:
        return []
    if isinstance(payload, dict) and payload.get("__dataframe__"):
        return payload["records"]
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        # some endpoints return {ticker: [...]} or {"data": [...]}
        out: list[dict] = []
        for k, v in payload.items():
            if isinstance(v, list):
                for r in v:
                    if isinstance(r, dict):
                        out.append({"__container_key__": k, **r})
        return out
    return []


def pick(meta: dict, *names: str):
    want = {norm_key(n) for n in names}
    for k, v in meta.items():
        if norm_key(k.split(".")[-1]) in want:
            return v
    return None


def to_long(records: Iterable[dict], source: dict) -> pd.DataFrame:
    """Long format: one row per (record, numeric line item)."""
    rows = []
    for i, rec in enumerate(records):
        meta, items = split_record(rec)
        base = {
            "ticker": pick(meta, "ticker", "organcode", "symbol", "__container_key__") or rec.get("__container_key__"),
            "year": pick(meta, "year", "yearreport", "fiscalyear"),
            "quarter": pick(meta, "quarter", "quarterreport", "lengthreport"),
            "audited_meta": pick(meta, "audited", "isaudited", "auditstatus", "auditedstatus"),
            "unit_meta": pick(meta, "unit", "currency"),
            "report_date_meta": pick(meta, "reportdate", "publicdate", "updatedate"),
            "record_index": i,
            "meta_json": _json(meta),
            **source,
        }
        for path, val in items.items():
            rows.append({**base, "field_path": path,
                         "value": float(val) if _is_number(val) else None,
                         "value_raw": None if _is_number(val) else (None if val is None else str(val)[:200]),
                         "is_null": val is None})
    return pd.DataFrame(rows)


def _json(d: dict) -> str:
    import json
    return json.dumps(d, ensure_ascii=False, default=str)
