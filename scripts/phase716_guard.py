"""Enforce the persistent Phase 7.16 resource budgets."""

import json
import sys
import time
from pathlib import Path

import psutil

from scripts import phase70_support as support

BASE = "dbe08fba35710b25fddc39e83162d512b736d87a"
ROOT = Path("artifacts/phase716")
RUN = Path("runs/phase716")


def spent(exclude=None):
    total = 0.0
    for marker in RUN.glob("research-*.started"):
        if marker.stem == exclude:
            continue
        proof = ROOT / f"{marker.stem}-resources.json"
        if proof.exists():
            total += json.loads(proof.read_bytes())["seconds"]
        else:
            total += time.time() - float(marker.read_text())
    return total


def main():
    label, *command = sys.argv[1:]
    support.ROOT, support.RUN = ROOT, RUN
    RUN.mkdir(parents=True, exist_ok=True)
    session = ROOT / "session.json"
    if not session.exists():
        support.write_json(session, {"start_epoch": time.time(), "baseline": BASE})
    original_children = psutil.Process.children

    def safe_children(process, *args, **kwargs):
        try:
            return original_children(process, *args, **kwargs)
        except psutil.NoSuchProcess:
            return []

    psutil.Process.children = safe_children
    if label.startswith("research-"):
        marker = RUN / f"{label}.started"
        prior, start = spent(), time.time()
        with marker.open("x", encoding="ascii") as stream:
            stream.write(str(start))
        phase_budget = support.budget

        def budget():
            if prior + time.time() - start >= 1800:
                raise RuntimeError("Cumulative 1800-second research cutoff")
            return phase_budget()

        support.budget = budget
    support.budget()
    support.guard(label, command)


if __name__ == "__main__":
    main()
