"""Phase orchestrator. Every step is idempotent and resumes from checkpoints.

    python -m src.run_pipeline discover      # Phase 1-2: login, SDK probes, field catalog
    python -m src.run_pipeline pilot         # Phase 3: universe, pilot sample, pilot fetch
    python -m src.run_pipeline full          # Phase 5: full universe extraction
    python -m src.run_pipeline build [--allow-proposed]   # Phase 6-7: normalise, QA, panel, audit
"""
from __future__ import annotations

import subprocess
import sys

PY = sys.executable
STEPS = {
    "discover": [["src.discover_api"], ["src.discover_financial_items"]],
    "pilot": [["src.fetch_universe"],
              ["src.fetch_financial_statements", "--pilot"],
              ["src.fetch_financial_ratios", "--pilot"],
              ["src.fetch_market_data", "--pilot"],
              ["src.discover_financial_items"]],
    "full": [["src.fetch_universe"],
             ["src.fetch_financial_statements"],
             ["src.fetch_financial_ratios"],
             ["src.fetch_market_data"],
             ["src.discover_financial_items"]],
    "build": [["src.fetch_related_party_data"], ["src.normalize_data"], ["src.validate_data"],
              ["src.build_panel"], ["src.treatment_identification"], ["src.feasibility_audit"],
              ["src.deliverables_status"]],
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        print(__doc__)
        sys.exit(2)
    extra = sys.argv[2:]
    for mod, *args in STEPS[sys.argv[1]]:
        cmd = [PY, "-m", mod, *args]
        if mod == "src.normalize_data":
            cmd += extra
        print(">>", " ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"step {mod} failed (exit {r.returncode}); fix and rerun - completed calls are checkpointed")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
