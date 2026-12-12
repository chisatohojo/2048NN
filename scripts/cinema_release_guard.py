"""Separate presentation-production budget; completed research costs remain sealed."""

import json
import sys
import time
from pathlib import Path

import psutil

from scripts import phase718_guard as guard


def main():
    root, run = Path("artifacts/cinema-release"), Path("runs/cinema-release")
    root.mkdir(exist_ok=True)
    run.mkdir(exist_ok=True)
    session = root / "session.json"
    if not session.exists():
        session.write_text(
            json.dumps(
                {
                    "start": time.time(),
                    "preparation_seconds": 180,
                    "scope": "New presentation-only request; prior completed costs retained",
                    "prior_ledger": "artifacts/cinema-fix/completion-audit.json",
                }
            )
        )
    state = json.loads(session.read_bytes())
    resume = root / "resume-accounting.json"
    inactive = json.loads(resume.read_bytes())["excluded_seconds"] if resume.exists() else 0

    def budget():
        if time.time() - state["start"] + 180 - inactive >= 6900:
            raise RuntimeError("Production phase cutoff")
        size = sum(p.stat().st_size for base in (root, run) for p in base.rglob("*") if p.is_file())
        target = Path("runs/cinema/2048-final-release.mp4")
        if target.exists():
            size += target.stat().st_size
        if size > 1900000000:
            raise RuntimeError("Production artifact cutoff")
        if sys.argv[1] == "render" and time.time() - state["start"] - inactive >= 1750:
            raise RuntimeError("Production render cutoff")

    psutil.Process().cpu_affinity([2, 4])
    guard.ROOT, guard.RUN = root, run
    guard.support.budget = budget
    guard.main()


if __name__ == "__main__":
    main()
