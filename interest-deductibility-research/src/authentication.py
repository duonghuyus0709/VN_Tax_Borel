"""FiinQuant authentication.

Credentials are read from the environment (FIINQUANT_USERNAME /
FIINQUANT_PASSWORD), optionally loaded from a local, git-ignored `.env` file.
They are never logged, printed or persisted by the pipeline.

Usage:
    python -m src.authentication          # login check, writes no secrets
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from src.common import ROOT, get_logger, now_utc, sdk_version

log = get_logger("authentication")
_CLIENT = None


class CredentialsMissing(RuntimeError):
    pass


def _credentials() -> tuple[str, str]:
    load_dotenv(ROOT / ".env", override=False)
    user = os.environ.get("FIINQUANT_USERNAME", "").strip()
    pwd = os.environ.get("FIINQUANT_PASSWORD", "")
    if not user or not pwd:
        raise CredentialsMissing(
            "FIINQUANT_USERNAME / FIINQUANT_PASSWORD are not set. Copy .env.example "
            "to .env in the project root and fill them in (the file is git-ignored).")
    return user, pwd


class ServiceExpired(RuntimeError):
    pass


# Token claims that describe entitlements. Identity claims (name, e-mail, user id,
# group name, ...) are deliberately excluded and never logged or written.
ENTITLEMENT_CLAIMS = ["service_type", "list_package", "list_feature", "role", "start_date", "end_date",
                      "hitcount_permonth", "comgroup_limit", "ticker_limit", "timerange_limit",
                      "datarange_limit", "per_minute", "per_hour", "per_day", "per_month", "enabled", "exp"]


def _jwt_payload(token: str) -> dict:
    import base64
    import json
    seg = token.split(".")[1]
    seg += "=" * (-len(seg) % 4)
    return json.loads(base64.urlsafe_b64decode(seg))


def entitlement(client) -> dict:
    """Entitlements of the logged-in account, read from its own access token."""
    import base64
    import datetime as dt
    import gzip
    tok = client.FundamentalAnalysis().access_token_func()
    claims = _jwt_payload(tok)
    out = {k: claims.get(k) for k in ENTITLEMENT_CLAIMS if k in claims}
    try:
        apis = gzip.decompress(base64.b64decode(claims.get("list_api", ""))).decode()
        out["list_api"] = sorted(a for a in apis.split(",") if a)
    except Exception as e:
        out["list_api"] = f"undecodable: {e}"
    end = claims.get("end_date")
    try:
        end_d = dt.datetime.strptime(end, "%d/%m/%Y").date()
        out["service_end_date_iso"] = end_d.isoformat()
        out["service_active"] = dt.date.today() <= end_d
    except Exception:
        out["service_active"] = None
    return out


def get_client(require_active: bool = True):
    """Return a logged-in FiinSession client (cached for the process).

    With require_active=True, raises ServiceExpired when the token's service
    end_date has passed, so no fetch script can record expired-service
    responses as genuine empty results."""
    global _CLIENT
    if _CLIENT is None:
        from FiinQuantX import FiinSession  # imported lazily: SDK is heavy
        user, pwd = _credentials()
        _CLIENT = FiinSession(username=user, password=pwd).login()
        log.info("login succeeded (sdk %s)", sdk_version())
    if require_active:
        ent = entitlement(_CLIENT)
        if ent.get("service_active") is False:
            raise ServiceExpired(
                f"FiinQuant service period ended on {ent.get('end_date')} "
                f"(package {ent.get('list_package')}). Login works but every data endpoint "
                "returns 'Service has expired'. Renew the subscription, then rerun; "
                "nothing has been checkpointed.")
    return _CLIENT


def check() -> dict:
    out = {"checked_at": now_utc(), "sdk_version": sdk_version(),
           "credentials_present": False, "login_ok": False, "error": None}
    try:
        _credentials()
        out["credentials_present"] = True
        c = get_client(require_active=False)
        out["login_ok"] = True
        out["entitlement"] = entitlement(c)
    except CredentialsMissing as e:
        out["error"] = str(e)
    except Exception as e:  # SDK raises HTTP 400 for bad user/password
        msg = str(e)
        user = os.environ.get("FIINQUANT_USERNAME")
        if user:
            msg = msg.replace(user, "<username>")
        out["error"] = f"{type(e).__name__}: {msg[:500]}"
    return out


if __name__ == "__main__":
    res = check()
    for k, v in res.items():
        print(f"{k}: {v}")
    sys.exit(0 if res["login_ok"] else 1)
