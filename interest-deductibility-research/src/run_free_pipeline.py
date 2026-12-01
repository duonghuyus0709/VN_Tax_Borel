"""Post-extraction steps of the free-source path (idempotent).

    python -m src.run_free_pipeline
"""
from __future__ import annotations

import subprocess
import sys

STEPS = ["src.extract_notes --workers 4",        # combines per-document checkpoints (no re-OCR)
         "src.extract_documents --workers 4",    # combines per-document checkpoints
         "src.tax_disclosures", "src.build_free_panel", "src.cross_source_validation",
         "src.treatment_evidence", "src.free_item_mapping", "src.build_universe_free", "src.fetch_related_party_data",
         "src.build_panel", "src.disclosure_validation", "src.validate_data", "src.feasibility_audit",
         "src.pilot_assessment", "src.free_feasibility",
         "src.free_source_report", "src.deliverables_status"]


def main():
    for st in STEPS:
        mod, *args = st.split()
        print(">>", st, flush=True)
        r = subprocess.run([sys.executable, "-m", mod, *args])
        if r.returncode != 0:
            print(f"step {mod} failed ({r.returncode})")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
