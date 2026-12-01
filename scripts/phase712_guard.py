"""Run Phase 7.12 commands under a persistent time and processor budget."""

import json
import sys
import time
from pathlib import Path

import psutil

from scripts import phase70_support as support

BASE = "51b84d24161bbf19926f33a079813193d9ee0a2f"
ROOT = Path("artifacts/phase712")
RUN = Path("runs/phase712")


def cumulative_budget(label, phase_budget):
    if not label.startswith("diagnosis"):
        return phase_budget
    spent = 0.0
    started = time.time()
    for path in RUN.glob("diagnosis*.started"):
        evidence = ROOT / f"{path.stem}-resources.json"
        if evidence.is_file():
            spent += json.loads(evidence.read_bytes())["seconds"]
        else:
            # No signed-off monitor record means all elapsed time is reserved.
            spent += started - float(path.read_text())
    with (RUN / f"{label}.started").open("x", encoding="ascii") as handle:
        handle.write(str(started))

    def budget():
        if spent + time.time() - started > 1770:
            raise RuntimeError("Cumulative 1770-second diagnosis stop")
        return phase_budget()

    return budget


def main():
    label, *command = sys.argv[1:]
    support.ROOT = ROOT
    support.RUN = RUN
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
    support.budget()
    support.budget = cumulative_budget(label, support.budget)
    support.guard(label, command)


if __name__ == "__main__":
    main()
