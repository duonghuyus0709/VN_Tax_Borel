"""Access failures printed by the SDK must never be checkpointed as empty results.
Message strings are the ones observed from FiinQuantX 0.1.73 on 2026-12-01."""
from src.common import classify_printed


def test_expired_service_messages():
    assert classify_printed("Permission error: Service has expired.") == "auth_error"
    assert classify_printed("Error fetching ratios for HPG: Service has expired.") == "auth_error"


def test_history_limit_message():
    msg = "Your package FiinQuant.Premium can't access data for [2016, 2024] 2013,2019. You can only access from 2021 to present"
    assert classify_printed(msg) == "permission_denied"


def test_benign_output():
    assert classify_printed("Fetching data, it may take a while. Please wait...") is None
