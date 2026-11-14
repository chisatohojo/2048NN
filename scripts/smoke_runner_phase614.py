"""Exercise the actual checkpoint runner on five disjoint technical games."""

import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

from scripts import experiment_phase614 as runner  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402


def main():
    old = json.loads(Path("configs/phase611-plan.json").read_text())
    root = Path("runs/phase614-technical-runner")
    root.mkdir(exist_ok=False)
    config = {"models": old["teachers"], "threshold": old["threshold"],
              "node_budget": old["budget"], "seed_start": 153200000000000,
              "seed_count": 1, "source_sha256": {}, "preflight_seconds": 120,
              "limits": {"seconds": 6900, "rss_bytes": 1073741824}}
    plan = root / "plan.json"
    plan.write_text(json.dumps(config), encoding="utf-8")
    runner.ROOT = root
    runner.PLAN = plan
    runner.subprocess.check_output = lambda *args, **kwargs: ""
    runner.main()
    first = list(Store(root / "records").iter_records())
    runner.main()
    second = list(Store(root / "records").iter_records())
    if first != second:
        raise ValueError("Runner repeated or modified completed games")
    events = [s["_event"] for _, s in first if "_event" in s]
    if len(events) != 5 or [r["id"] for r in events] != [f"0/{i}" for i in range(5)]:
        raise ValueError("Technical runner events missing or duplicated")
    result = {"games": len(events), "reached_4096": sum(x["reached_4096"] for x in events),
              "records": len(first), "resume_duplicates": 0}
    if result["reached_4096"] == 0:
        raise ValueError("Technical runner did not exercise branches")
    with Path("artifacts/phase614/runner-smoke.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
