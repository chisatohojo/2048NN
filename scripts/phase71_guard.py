"""Apply the existing bounded-process guard to the Phase 7.1 workspace."""

import sys
import time
from pathlib import Path

import scripts.phase70_support as guard

ROOT = Path("artifacts/phase71")
RUN = Path("runs/phase71")
BASE = "223dae6d32125d00b48851bd7fb283892096f5f2"

guard.ROOT = ROOT
guard.RUN = RUN


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "session.json").exists():
        guard.write_json(ROOT / "session.json", {"start_epoch": time.time(), "baseline": BASE})
    guard.budget()
    guard.guard(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    main()
