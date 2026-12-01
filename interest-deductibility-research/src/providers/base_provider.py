"""Provider interface (internal to this project) and shared retrieval utilities.

The method names below are this project's own interface. They are NOT the names of
any third-party API. Each provider implements what its source legitimately offers
and raises NotSupported (with a reason) otherwise.

Access rules enforced here:
  * only public, unauthenticated pages/files or sources the user is licensed for;
  * robots.txt is checked before fetching from a host;
  * strictly sequential requests with a per-host minimum interval;
  * no undocumented JSON back-ends, no auth bypass, no paywall circumvention.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.robotparser
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from src.common import METADATA, RAW, get_logger, now_utc

UA = "interest-deductibility-research/0.2 (academic, non-commercial; polite crawler)"
log = get_logger("providers")


class NotSupported(Exception):
    """The source does not offer this data, or it cannot be obtained legitimately."""


@dataclass
class RetrievalMeta:
    source_provider: str
    source_url: str
    source_document: str | None = None
    retrieval_timestamp: str = field(default_factory=now_utc)
    fiscal_period: str | None = None
    statement_type: str | None = None          # separate | consolidated | unspecified
    audit_status: str | None = None            # audited | reviewed | unaudited | unknown
    source_version: str | None = None
    checksum: str | None = None
    verification_status: str = "unverified"    # unverified | cross_checked | verified_against_pdf

    def to_dict(self):
        return asdict(self)


class PoliteSession:
    """requests.Session with robots.txt checks and per-host throttling."""

    def __init__(self, min_interval: float = 3.0):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.min_interval = min_interval
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def allowed(self, url: str) -> bool:
        host = urllib.parse.urlsplit(url)
        base = f"{host.scheme}://{host.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.s.get(base + "/robots.txt", timeout=20)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                else:
                    rp = None          # no robots.txt (404 etc.): no stated restriction
            except requests.RequestException:
                rp = None
            self._robots[base] = rp
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(UA, url)

    def get(self, url: str, **kw) -> requests.Response:
        if not self.allowed(url):
            raise NotSupported(f"robots.txt disallows {url}")
        host = urllib.parse.urlsplit(url).netloc
        gap = self.min_interval - (time.monotonic() - self._last.get(host, 0))
        if gap > 0:
            time.sleep(gap)
        self._last[host] = time.monotonic()
        for attempt in range(4):
            try:
                r = self.s.get(url, timeout=kw.pop("timeout", 120), **kw)
                if r.status_code in (429, 503):
                    time.sleep(30 * (attempt + 1))
                    continue
                return r
            except requests.RequestException as e:
                log.warning("GET %s failed (%s), retry %d", url, e, attempt + 1)
                time.sleep(5 * 2 ** attempt)
        raise RuntimeError(f"GET failed after retries: {url}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BaseProvider:
    name = "base"
    #: capability -> {"status": supported|not_supported|untested|requires_key, "note": ...}
    capabilities: dict[str, dict] = {}

    def __init__(self):
        self.ckpt_dir = RAW / "providers" / self.name   # provider-specific checkpoints
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _unsupported(self, what: str):
        cap = self.capabilities.get(what, {})
        raise NotSupported(f"{self.name}.{what}: {cap.get('note', 'not offered by this source')}")

    # ---- project interface -------------------------------------------------
    def get_company_universe(self): self._unsupported("get_company_universe")
    def get_company_information(self, ticker): self._unsupported("get_company_information")
    def get_income_statement(self, ticker, **kw): self._unsupported("get_income_statement")
    def get_balance_sheet(self, ticker, **kw): self._unsupported("get_balance_sheet")
    def get_cash_flow_statement(self, ticker, **kw): self._unsupported("get_cash_flow_statement")
    def get_financial_ratios(self, ticker, **kw): self._unsupported("get_financial_ratios")
    def get_market_data(self, ticker, **kw): self._unsupported("get_market_data")
    def get_financial_report_documents(self, ticker, **kw): self._unsupported("get_financial_report_documents")
    def get_annual_report_documents(self, ticker, **kw): self._unsupported("get_annual_report_documents")

    def capability_report(self) -> dict:
        return {"provider": self.name, "capabilities": self.capabilities}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


MANIFEST_CSV = METADATA / "document_manifest.csv"
