"""Persistent Phase 7.34 wall, research, CPU, RSS and artifact accounting."""

import json
import time
from pathlib import Path

from scripts import phase718_guard as guard

BASE = "054d8a4c64cc057d1c267677a18dc190774438d2"
ROOT = Path("artifacts/phase734")
RUN = Path("runs/phase734")
PREPARATION_SECONDS = 180


def phase_seconds():
    pause = ROOT / "resume-accounting.json"
    excluded = json.loads(pause.read_bytes())["excluded_inactive_seconds"] if pause.exists() else 0
    return (
        time.time()
        - json.loads((ROOT / "session.json").read_bytes())["start_epoch"]
        + PREPARATION_SECONDS
        - excluded
    )


def research_seconds(exclude=None):
    total = 0.0
    for marker in RUN.glob("research-*.started"):
        if marker.stem == exclude:
            continue
        proof = ROOT / f"{marker.stem}-resources.json"
        total += (
            json.loads(proof.read_bytes())["seconds"]
            if proof.exists()
            else time.time() - float(marker.read_text())
        )
    return total


def main():
    guard.BASE, guard.ROOT, guard.RUN = BASE, ROOT, RUN

    def budget():
        # Same conservative limit, charging every processing interval and preparation;
        # the sealed no-process interruption is separate from processing time.
        elapsed = phase_seconds()
        if elapsed >= 6900:
            raise RuntimeError("Phase 7.34 conservative safe cutoff")
        return elapsed

    guard.support.budget = budget
    guard.main()


if __name__ == "__main__":
    main()
