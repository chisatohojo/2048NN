"""Technical end-to-end test of immutable evaluation events and resume."""

import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

from learning_2048_phase61.model import load_checkpoint, save_checkpoint  # noqa: E402
from scripts import eval_phase616r as evaluator  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402


def main():
    base = json.loads(Path("configs/phase614-plan.json").read_text())
    root = Path("runs/phase616r-eval-smoke")
    (root / "train").mkdir(parents=True, exist_ok=False)
    for i in range(5):
        w, _ = load_checkpoint(base["models"][str(i)]["path"])
        save_checkpoint(root / "train" / f"model-{i}-batch-29.npz", w,
                        {"model": i, "next_source": 300, "technical": True})
    evaluator.ROOT = root
    plan = {"models": base["models"], "threshold": base["threshold"],
            "node_budget": base["node_budget"], "source_sha256": {},
            "limits": {"seconds": 6900, "rss_bytes": 1073741824}}
    start = time.monotonic()
    evaluator.evaluation(plan, start, 120, "evaluation", 178300000000000, 1)
    first = list(Store(root / "evaluation" / "records").iter_records())
    evaluator.evaluation(plan, start, 120, "evaluation", 178300000000000, 1)
    second = list(Store(root / "evaluation" / "records").iter_records())
    if first != second or len(first) != 5:
        raise ValueError("Technical evaluation resume mismatch")
    arrivals = sum(r[1]["result"]["prefix"]["reached"] for r in first)
    if not arrivals:
        raise ValueError("Technical evaluation did not exercise branches")
    out = {"technical_only": True, "games": len(first), "arrivals": arrivals,
           "duplicate_games_on_resume": 0, "seconds": time.monotonic()-start}
    with Path("artifacts/phase616r/eval-smoke.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
