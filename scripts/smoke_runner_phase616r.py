"""Exercise training checkpoints and A/Z/B on separate technical seeds."""

import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase61.two_stage import TwoStagePolicy  # noqa: E402
from scripts import train_phase616r as trainer  # noqa: E402
from scripts.eval_phase616r import evaluate_game  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402


def main():
    base = json.loads(Path("configs/phase614-plan.json").read_text())
    plan = {"models": base["models"], "threshold": base["threshold"],
            "node_budget": base["node_budget"], "source_sha256": {},
            "train_games_per_model": 1, "batch_size": 1, "updates_per_model": 100,
            "train_seed_start": 178400000000000, "branch_seed_start": 178500000000000,
            "limits": {"seconds": 6900, "rss_bytes": 1073741824}}
    root = Path("runs/phase616r-runner-smoke-v2")
    root.mkdir(exist_ok=False)
    trainer.ROOT = root
    start = time.monotonic()
    if not trainer.train(plan, start, 120):
        raise RuntimeError("Technical training did not finish")
    before = list(Store(root / "train" / "records").iter_records())
    if len(before) != 5 or not trainer.train(plan, start, 120):
        raise RuntimeError("Technical training resume failed")
    after = list(Store(root / "train" / "records").iter_records())
    if before != after:
        raise ValueError("Completed technical batches changed")
    reached = 0
    for i in range(5):
        source, _ = load_checkpoint(base["models"][str(i)]["path"])
        trained, _ = load_checkpoint(root / "train" / f"model-{i}-batch-00.npz")
        policy, z = TwoStagePolicy(source, trained), TwoStagePolicy(source)
        result = evaluate_game(policy, z.stage2, 178600000000000+i, plan)
        reached += int(result["prefix"]["reached"])
    if reached == 0:
        raise RuntimeError("Technical A/Z/B games had no 4096 arrival")
    summary = {"technical_only": True, "training_batches": len(before),
               "resume_replayed_batches": 0, "evaluation_games": 5, "arrivals": reached,
               "seconds": time.monotonic()-start}
    path = Path("artifacts/phase616r/runner-smoke-v2.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
