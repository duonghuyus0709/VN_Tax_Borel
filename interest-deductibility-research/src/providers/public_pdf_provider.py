"""Download of public disclosure documents + document manifest.

A manifest row is written ONLY after a file has actually been downloaded and
validated. Identical files (same SHA-256) are stored once; later duplicates are
recorded as `duplicate_of`. Failed downloads are logged with their reason in
data/metadata/document_download_log.csv, not in the manifest.
"""
from __future__ import annotations

import re
import urllib.parse
from pathlib import Path

import pandas as pd

from src.common import METADATA, RAW, now_utc
from src.providers.base_provider import MANIFEST_CSV, BaseProvider, PoliteSession, log, sha256_file

DOC_DIR = RAW / "documents"
FAIL_LOG = METADATA / "document_download_log.csv"
MANIFEST_COLS = ["firm_id", "ticker", "company_name", "tax_id", "fiscal_year", "fiscal_quarter", "period_type",
                 "statement_type", "audit_status", "document_type", "restated", "label", "document_url",
                 "source_provider", "listing_url", "publication_date", "retrieval_date", "local_path",
                 "file_format", "file_size", "page_count", "has_text_layer", "sha256", "duplicate_of",
                 "download_status", "verification_status"]


def load_manifest() -> pd.DataFrame:
    if MANIFEST_CSV.exists():
        return pd.read_csv(MANIFEST_CSV, dtype=str)
    return pd.DataFrame(columns=MANIFEST_COLS)


def _append(path: Path, row: dict, cols: list[str]):
    df = pd.DataFrame([row]).reindex(columns=cols)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def pdf_check(p: Path) -> dict:
    import pymupdf
    try:
        with pymupdf.open(p) as d:
            n = d.page_count
            sample = range(min(n, 6))
            chars = sum(len(d[i].get_text("text").strip()) for i in sample)
            return {"page_count": n, "has_text_layer": chars > 200 * len(sample) * 0.5, "valid": n > 0}
    except Exception as e:
        return {"page_count": None, "has_text_layer": None, "valid": False, "error": str(e)[:200]}


def _publication_date(url: str) -> str | None:
    """Best effort: a dd mm yyyy or yyyymmdd stamp in the CDN filename. Marked as inferred."""
    f = urllib.parse.unquote(url.rsplit("/", 1)[-1])
    m = re.search(r"(20\d{2})(\d{2})(\d{2})_", f) or re.search(r"_(\d{2})(\d{2})(20\d{2})\d{6}", f)
    if not m:
        return None
    g = m.groups()
    y, mo, d = (g[0], g[1], g[2]) if len(g[0]) == 4 else (g[2], g[1], g[0])
    if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
        return f"{y}-{mo}-{d} (inferred from filename)"
    return None


class PublicPdfProvider(BaseProvider):
    name = "public_pdf"
    capabilities = {"download": {"status": "supported", "note": "static public files; robots-checked; throttled"}}

    def __init__(self, min_interval: float = 4.0):
        super().__init__()
        self.http = PoliteSession(min_interval=min_interval)

    def download(self, doc: dict, source_provider: str) -> dict | None:
        man = load_manifest()
        if len(man) and (man["document_url"] == doc["document_url"]).any():
            return None  # already downloaded (checkpoint)
        url = doc["document_url"]
        fname = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
        fmt = fname.rsplit(".", 1)[-1].lower() if "." in fname else "unknown"
        dest_dir = DOC_DIR / source_provider / doc["ticker"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest_dir / (fname + ".part")
        try:
            r = self.http.get(url, stream=True)
        except Exception as e:
            _append(FAIL_LOG, {"document_url": url, "ticker": doc["ticker"], "at": now_utc(), "reason": str(e)[:300]},
                    ["document_url", "ticker", "at", "reason"])
            return None
        if r.status_code != 200:
            _append(FAIL_LOG, {"document_url": url, "ticker": doc["ticker"], "at": now_utc(),
                               "reason": f"HTTP {r.status_code}"}, ["document_url", "ticker", "at", "reason"])
            return None
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
        sha = sha256_file(tmp)
        dup = man.loc[man["sha256"] == sha, "local_path"] if len(man) else pd.Series(dtype=str)
        if len(dup):
            tmp.unlink()
            local, dup_of = dup.iloc[0], dup.iloc[0]
        else:
            final = dest_dir / f"{sha[:12]}_{fname}"
            tmp.replace(final)
            local, dup_of = str(final.relative_to(RAW.parents[1])), None
        chk = pdf_check(RAW.parents[1] / local) if fmt == "pdf" else {"page_count": None, "has_text_layer": None,
                                                                       "valid": fmt in ("rar", "zip", "xls", "xlsx", "doc", "docx")}
        row = {**{k: doc.get(k) for k in MANIFEST_COLS if k in doc},
               "document_url": url, "source_provider": source_provider,
               "publication_date": _publication_date(url), "retrieval_date": now_utc(), "local_path": local,
               "file_format": fmt, "file_size": (RAW.parents[1] / local).stat().st_size,
               "page_count": chk.get("page_count"), "has_text_layer": chk.get("has_text_layer"),
               "sha256": sha, "duplicate_of": dup_of,
               "download_status": "ok" if chk.get("valid") else "invalid_file",
               "verification_status": "label_only"}   # period/scope from listing label, not yet checked in the PDF
        _append(MANIFEST_CSV, row, MANIFEST_COLS)
        log.info("downloaded %s %s %s %s -> %s (%s pages, text=%s)", doc["ticker"], doc.get("fiscal_year"),
                 doc.get("period_type"), doc.get("statement_type"), local, row["page_count"], row["has_text_layer"])
        return row
