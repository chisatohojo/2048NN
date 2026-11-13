"""New-seed full-game selective-search safety and timing check."""

import json
import os
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play  # noqa: E402
from learning_2048_phase610.expectimax_fast import play_selective  # noqa: E402


def main():
    sources = json.loads(Path("configs/phase610-plan.json").read_text())["teachers"]
    calibration = json.loads(Path("artifacts/phase611/calibration.json").read_text())
    threshold = calibration["threshold"]
    budget = calibration["node_budget"]
    rows = []
    for i in range(5):
        w, _ = load_checkpoint(sources[str(i)]["path"])
        seed = 122000000000000 + i
        chance = np.random.default_rng(seed).random((4002, 2))
        ties = np.random.default_rng(seed + 2**40).random(4000)
        old = play(w, chance, ties, 0, 2)
        off = play_selective(w, chance, ties, 0, -1.0, budget)
        if old[0] != off[0] or old[1] != off[1] or not np.array_equal(old[10], off[10]):
            raise ValueError("Disabled-selective policy differs")
        tick = time.perf_counter()
        result = play_selective(w, chance, ties, 0, threshold, budget)
        seconds = time.perf_counter() - tick
        if result[7] > budget or result[9] > result[8]:
            raise ValueError("Node or fallback limit")
        rows.append(
            {
                "model": i,
                "seed": seed,
                "score": int(result[0]),
                "max_tile": 1 << int(result[1]),
                "steps": result[2],
                "max_nodes": result[7],
                "triggers": result[8],
                "aborted": result[9],
                "seconds": seconds,
                "rss": psutil.Process().memory_info().rss,
            }
        )
    output = Path("artifacts/phase611/smoke.json")
    with output.open("x", encoding="utf-8") as f:
        json.dump({"games": rows, "threshold": threshold, "budget": budget}, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                "games": len(rows),
                "steps": sum(r["steps"] for r in rows),
                "triggers": sum(r["triggers"] for r in rows),
                "aborted": sum(r["aborted"] for r in rows),
                "seconds": sum(r["seconds"] for r in rows),
                "max_nodes": max(r["max_nodes"] for r in rows),
            }
        )
    )


if __name__ == "__main__":
    main()
