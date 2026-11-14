"""Technical B/C smoke on separate seeds; never used for model selection."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import play2, play_selective  # noqa: E402


def main():
    prior = json.loads(Path("configs/phase611-plan.json").read_text())
    rows = []
    for i in range(5):
        item = prior["teachers"][str(i)]
        path = Path(item["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Model changed")
        w, _ = load_checkpoint(path)
        before = hashlib.sha256(w.tobytes()).hexdigest()
        seed = 134000000000000 + i
        chance = np.random.default_rng(seed).random((202, 2))
        ties = np.random.default_rng(seed + 2**40).random(200)
        b = play2(w, chance, ties, 0)
        tick = time.perf_counter()
        c = play_selective(w, chance, ties, 0, prior["threshold"], prior["budget"])
        seconds = time.perf_counter() - tick
        if (
            c[7] > prior["budget"]
            or c[9] > c[8]
            or hashlib.sha256(w.tobytes()).hexdigest() != before
        ):
            raise ValueError("Safety or weights mismatch")
        rows.append(
            {
                "model": i,
                "seed": seed,
                "B_steps": b[2],
                "C_steps": c[2],
                "max_nodes": c[7],
                "triggers": c[8],
                "fallbacks": c[9],
                "seconds": seconds,
                "rss": psutil.Process().memory_info().rss,
            }
        )
    output = Path("artifacts/phase612/evaluation-smoke.json")
    with output.open("x", encoding="utf-8") as f:
        json.dump({"games": rows}, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                "games": len(rows),
                "steps": sum(x["C_steps"] for x in rows),
                "triggers": sum(x["triggers"] for x in rows),
                "fallbacks": sum(x["fallbacks"] for x in rows),
                "max_nodes": max(x["max_nodes"] for x in rows),
            }
        )
    )


if __name__ == "__main__":
    main()
