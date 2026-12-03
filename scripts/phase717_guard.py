"""Persistent resource monitoring for Phase 7.17."""

import json
import sys
import time
from pathlib import Path

import psutil

from scripts import phase70_support as support

BASE = "36108e1ea3671da042d3f0de8a8e7e49d0c244d1"
ROOT = Path("artifacts/phase717")
RUN = Path("runs/phase717")


def spent(exclude=None):
    elapsed = 0.0
    for marker in RUN.glob("research-*.started"):
        if marker.stem != exclude:
            proof = ROOT / f"{marker.stem}-resources.json"
            elapsed += (
                json.loads(proof.read_bytes())["seconds"]
                if proof.exists()
                else time.time() - float(marker.read_text())
            )
    return elapsed


def main():
    label, *command = sys.argv[1:]
    support.ROOT, support.RUN = ROOT, RUN
    RUN.mkdir(parents=True, exist_ok=True)
    session = ROOT / "session.json"
    if not session.exists():
        support.write_json(session, {"start_epoch": time.time(), "baseline": BASE})
    original = psutil.Process.children

    def children(process, *args, **kwargs):
        try:
            return original(process, *args, **kwargs)
        except psutil.NoSuchProcess:
            return []

    psutil.Process.children = children
    if label.startswith("research-"):
        phase_budget = support.budget
        prior, started = spent(), time.time()
        with (RUN / f"{label}.started").open("x", encoding="ascii") as file:
            file.write(str(started))

        def budget():
            if prior + time.time() - started >= 1800:
                raise RuntimeError("Cumulative 1800-second research cutoff")
            return phase_budget()

        support.budget = budget
    support.budget()
    support.guard(label, command)


if __name__ == "__main__":
    main()
