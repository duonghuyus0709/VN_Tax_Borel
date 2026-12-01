"""Ownership history.

No FiinQuantX v0.1.73 method returns shareholder structure (see
api_capability_report.json -> sdk.session_methods). Point-in-time ownership must
come from annual reports / governance reports / HOSE-HNX disclosures (or a
licensed database such as FiinPro ownership module, if FiinGroup grants it
separately). Current ownership is never back-filled to earlier years.

This entry point delegates to the shared manual-collection loader.
"""
from src.fetch_related_party_data import main

if __name__ == "__main__":
    main()
