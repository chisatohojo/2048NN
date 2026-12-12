"""Repair budget continues the sealed cinema budget; inactive time is separate."""

import json
import sys
import time
from pathlib import Path

import psutil

from scripts import phase718_guard as guard

ROOT = Path("artifacts/cinema-fix")
RUN = Path("runs/cinema")


def main():
    ROOT.mkdir(exist_ok=True)
    session = ROOT / "session.json"
    old = json.loads((RUN / "terminal-proof.json").read_bytes())
    if not session.exists():
        session.write_text(
            json.dumps(
                {
                    "start": time.time(),
                    "prior_phase": old["phase_seconds"],
                    "prior_research": old["research_seconds"],
                }
            )
        )
    state = json.loads(session.read_bytes())
    guard.ROOT, guard.RUN = ROOT, RUN

    def budget():
        # Charge the initial inspection before this session marker conservatively.
        if state["prior_phase"] + 180 + time.time() - state["start"] >= 6900:
            raise RuntimeError("Cumulative cinema phase safe cutoff")
        spent = state["prior_research"]
        for marker in RUN.glob("repair-research-*.started"):
            proof = ROOT / (marker.stem + "-resources.json")
            spent += (
                json.loads(proof.read_bytes())["seconds"]
                if proof.exists()
                else time.time() - float(marker.read_text())
            )
        # Explicit user approval: combined research ceiling extended to 45 minutes.
        if sys.argv[1].startswith("repair-research-") and spent >= 2700:
            raise RuntimeError("Cumulative cinema research cutoff")

    guard.support.budget = budget
    psutil.Process().cpu_affinity([2, 4])
    if sys.argv[1].startswith("repair-research-"):
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
        (RUN / (sys.argv[1] + ".started")).open("x").write(str(time.time()))
    guard.main()


if __name__ == "__main__":
    main()
