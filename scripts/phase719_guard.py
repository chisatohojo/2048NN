"""Phase 7.19 persistent resource ledger; reuse the audited bounded runner."""

import json
import time
from pathlib import Path

from scripts import phase718_guard as guard

BASE = "3fa0c94b9f259406e2a2357e74fea3bb88a64c6b"
ROOT = Path("artifacts/phase719")
RUN = Path("runs/phase719")
START_RESERVE_SECONDS = 180


def phase_elapsed():
    session = json.loads((ROOT / "session.json").read_bytes())
    return time.time() - session["start_epoch"] + START_RESERVE_SECONDS


def research_spent():
    total = 0.0
    for marker in RUN.glob("research-*.started"):
        path = ROOT / f"{marker.stem}-resources.json"
        total += (
            json.loads(path.read_bytes())["seconds"]
            if path.exists()
            else time.time() - float(marker.read_text())
        )
    return total


def main():
    guard.BASE, guard.ROOT, guard.RUN = BASE, ROOT, RUN
    original_budget = guard.support.budget

    def budget():
        original_budget()
        elapsed = phase_elapsed()
        if elapsed >= 6900:
            raise RuntimeError("Phase 7.19 conservative whole-phase safe cutoff")
        return elapsed

    guard.support.budget = budget
    guard.main()


if __name__ == "__main__":
    main()
