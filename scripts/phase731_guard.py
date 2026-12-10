"""Persistent Phase 7.31 wall, research, CPU, RSS and artifact accounting."""

import json
import time
from pathlib import Path

from scripts import phase718_guard as guard

BASE = "0d099026589ada9ea0bad188965fcad7b209cdd2"
ROOT = Path("artifacts/phase731")
RUN = Path("runs/phase731")
PREPARATION_SECONDS = 180


def phase_seconds():
    return (
        time.time()
        - json.loads((ROOT / "session.json").read_bytes())["start_epoch"]
        + PREPARATION_SECONDS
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
    original = guard.support.budget

    def budget():
        original()
        elapsed = phase_seconds()
        if elapsed >= 6900:
            raise RuntimeError("Phase 7.31 conservative safe cutoff")
        return elapsed

    guard.support.budget = budget
    guard.main()


if __name__ == "__main__":
    main()
