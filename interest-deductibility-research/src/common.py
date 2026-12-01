"""Shared infrastructure: paths, config, logging, throttled + retried provider
calls, raw-response checkpointing and provenance.

Every provider call goes through `ProviderCaller.call`, which
  * enforces the sequential throttle from configs/data_source_config.yaml,
  * retries transient failures with exponential back-off and jitter,
  * never retries permission/auth errors (they are recorded as such),
  * stores the untouched response under data/raw/<dataset>/ with a sidecar
    provenance record (request parameters, timestamps, SDK version, SHA-256),
  * appends one line per call to data/metadata/call_manifest.jsonl.
A task whose raw file already exists with status ok/empty is skipped, which
makes every fetch script idempotent and resumable.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import gzip
import io
import hashlib
import json
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
METADATA = DATA / "metadata"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
DB_PATH = ROOT / "database" / "research.duckdb"
MANIFEST = METADATA / "call_manifest.jsonl"

for _p in (RAW, INTERIM, PROCESSED, METADATA, REPORTS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    fh = logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sdk_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("fiinquantx")
    except Exception:  # pragma: no cover
        return None


# ---------------------------------------------------------------- serialisation
def _json_default(o: Any):
    if isinstance(o, (dt.date, dt.datetime, pd.Timestamp)):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def to_jsonable(payload: Any) -> Any:
    """Convert a provider response to plain JSON without altering values."""
    if payload is None:
        return None
    if isinstance(payload, pd.DataFrame):
        return {"__dataframe__": True,
                "columns": [str(c) for c in payload.columns],
                "dtypes": {str(c): str(t) for c, t in payload.dtypes.items()},
                "records": json.loads(payload.to_json(orient="records", date_format="iso"))}
    return json.loads(json.dumps(payload, default=_json_default))


def payload_is_empty(payload: Any) -> bool:
    if payload is None:
        return True
    if isinstance(payload, pd.DataFrame):
        return payload.empty
    if isinstance(payload, (list, dict, tuple)):
        return len(payload) == 0
    return False


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_raw(dataset: str, task_key: str, payload: Any, meta: dict) -> Path:
    d = RAW / dataset
    d.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"meta": meta, "payload": to_jsonable(payload)},
                      ensure_ascii=False, default=_json_default).encode("utf-8")
    meta["sha256"] = sha256_bytes(body)
    path = d / f"{task_key}.json.gz"
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb") as fh:
        fh.write(body)
    tmp.replace(path)  # atomic: a crash never leaves a half-written checkpoint
    return path


def read_raw(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def raw_status(dataset: str, task_key: str) -> str | None:
    p = RAW / dataset / f"{task_key}.json.gz"
    if not p.exists():
        return None
    try:
        return read_raw(p)["meta"].get("status")
    except Exception:
        return "corrupt"


def append_manifest(rec: dict) -> None:
    with open(MANIFEST, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")


# ------------------------------------------------------------------- errors
@dataclass
class CallOutcome:
    status: str            # ok | empty | empty_with_message | permission_denied | auth_error |
                           # not_found | sdk_interface_error | error | skipped
    payload: Any
    http_status: int | None
    error: str | None
    attempts: int


def _http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if code is not None:
        return int(code)
    msg = str(exc)
    for c in (400, 401, 403, 404, 429, 500, 502, 503, 504):
        if f"{c} " in msg or f"{c}:" in msg or f"status {c}" in msg:
            return c
    return None


def _classify(code: int | None, msg: str) -> str:
    m = msg.lower()
    if code == 401 or "expired" in m or "unauthor" in m:
        return "auth_error"
    if code == 403 or "permission" in m or "not allowed" in m or "forbidden" in m:
        return "permission_denied"
    if code == 404:
        return "not_found"
    return "error"


# The SDK frequently prints access errors and returns an empty result instead of
# raising. Printed output is therefore captured and inspected; an empty result
# accompanied by one of these messages is an access failure, NOT an empty result.
ACCESS_MESSAGES = {
    "auth_error": ["service has expired", "unauthorized", "401 client error", "token expired"],
    "permission_denied": ["can't access data", "can only access from", "cannot access data","permission error", "forbidden", "403 client error", "not allowed",
                          "exceed", "limit reached", "no permission"],
}
# Exceptions that indicate a programming / SDK-interface problem: retrying cannot help.
NON_RETRYABLE_EXC = (AttributeError, TypeError, NameError, ImportError, KeyError)


def classify_printed(text: str) -> str | None:
    t = text.lower()
    for kind, pats in ACCESS_MESSAGES.items():
        if any(p in t for p in pats):
            return kind
    return None


class ProviderCaller:
    """Sequential, throttled, retried, checkpointed provider access."""

    def __init__(self, logger: logging.Logger | None = None):
        cfg = load_yaml("data_source_config.yaml")
        self.thr = cfg["throttle"]
        self.rty = cfg["retry"]
        self.log = logger or get_logger("provider")
        self._last = 0.0
        self.sdk_version = sdk_version()

    def _wait(self):
        gap = self.thr["min_interval_seconds"] - (time.monotonic() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.monotonic()

    def call(self, dataset: str, task_key: str, fn: Callable[[], Any],
             request: dict, force: bool = False) -> CallOutcome:
        if not force and raw_status(dataset, task_key) in ("ok", "empty"):
            return CallOutcome("skipped", None, None, None, 0)
        attempt, last_exc, code = 0, None, None
        started = now_utc()
        while attempt < self.rty["max_attempts"]:
            attempt += 1
            self._wait()
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    payload = fn()
                printed = buf.getvalue()
                if printed.strip():
                    self.log.info("%s/%s sdk output: %s", dataset, task_key, printed.strip()[:500])
                access = classify_printed(printed)
                if payload_is_empty(payload) and access:
                    self.log.error("%s/%s: SDK reported %s with empty result: %s",
                                   dataset, task_key, access, printed.strip()[:300])
                    return self._finish(dataset, task_key, request, started, access, None, None,
                                        f"sdk_printed: {printed.strip()[:1500]}", attempt)
                status = "empty" if payload_is_empty(payload) else "ok"
                if status == "empty" and printed.strip():
                    status = "empty_with_message"   # not checkpointed; reviewed manually
                return self._finish(dataset, task_key, request, started, status,
                                    payload, None, printed.strip()[:1500] or None, attempt)
            except NON_RETRYABLE_EXC as exc:
                self.log.error("%s/%s: non-retryable SDK interface error: %r", dataset, task_key, exc)
                return self._finish(dataset, task_key, request, started, "sdk_interface_error",
                                    None, None, repr(exc)[:2000], attempt)
            except Exception as exc:  # provider SDK raises heterogeneous errors
                if buf.getvalue().strip():
                    self.log.info("%s/%s sdk output: %s", dataset, task_key, buf.getvalue().strip()[:500])
                last_exc, code = exc, _http_status(exc)
                kind = _classify(code, str(exc) + " " + buf.getvalue())
                if code in self.rty["no_retry_status"] or kind in ("auth_error", "permission_denied"):
                    self.log.warning("%s/%s: non-retryable %s (%s): %s",
                                     dataset, task_key, kind, code, str(exc)[:300])
                    return self._finish(dataset, task_key, request, started, kind,
                                        None, code, str(exc)[:2000], attempt)
                if code in self.rty["rate_limit_status"]:
                    delay = self.rty["rate_limit_delay_seconds"]
                else:
                    delay = min(self.rty["max_delay_seconds"],
                                self.rty["base_delay_seconds"] * 2 ** (attempt - 1))
                delay += random.uniform(0, self.rty["jitter_seconds"])
                self.log.warning("%s/%s attempt %d failed (%s): %s; retry in %.1fs",
                                 dataset, task_key, attempt, code, str(exc)[:200], delay)
                time.sleep(delay)
        return self._finish(dataset, task_key, request, started, "error", None, code,
                            str(last_exc)[:2000], attempt)

    def _finish(self, dataset, task_key, request, started, status, payload, code, err, attempts):
        meta = {"dataset": dataset, "task_key": task_key, "request": request,
                "status": status, "http_status": code, "error": err,
                "attempts": attempts, "requested_at": started, "received_at": now_utc(),
                "provider": "FiinQuantX", "sdk_version": self.sdk_version}
        # Failed calls are written too so the failure is auditable, but they are
        # not treated as checkpoints and will be retried on the next run.
        path = write_raw(dataset, task_key, payload, meta)
        append_manifest({**meta, "path": str(path.relative_to(ROOT))})
        n = len(payload) if hasattr(payload, "__len__") else None
        self.log.info("%s/%s -> %s (rows=%s, attempts=%d)", dataset, task_key, status, n, attempts)
        return CallOutcome(status, payload, code, err, attempts)


def chunks(seq: list, n: int):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def batch_key(tickers: list[str]) -> str:
    """Stable short key for a ticker batch (order-independent)."""
    s = ",".join(sorted(tickers))
    return f"n{len(tickers)}_{hashlib.md5(s.encode()).hexdigest()[:10]}"


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path
