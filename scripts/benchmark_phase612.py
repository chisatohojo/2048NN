"""New-seed common-position two- versus selective-three-ply benchmark."""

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
from learning_2048_phase67.kernel import trace_game  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2, selective_values  # noqa: E402


def metrics(times):
    x = np.asarray(times, dtype=float) / 1e6
    return {
        "mean_ms": float(x.mean()),
        "median_ms": float(np.median(x)),
        "p95_ms": float(np.quantile(x, 0.95)),
        "p99_ms": float(np.quantile(x, 0.99)),
    }


def main():
    root = Path("runs/phase612-benchmark")
    root.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path("configs/phase611-plan.json").read_text())
    model = plan["teachers"]["0"]
    if hashlib.sha256(Path(model["path"]).read_bytes()).hexdigest() != model["sha256"]:
        raise ValueError("Model changed")
    weights, _ = load_checkpoint(model["path"])
    seed = 130000000000000
    chance = np.random.default_rng(seed).random((4002, 2))
    ties = np.random.default_rng(seed + 2**40).random(4000)
    zeros = tuple(
        np.zeros(s, np.float32) for s in ((64, 21), (64,), (32, 64), (32,), (4, 32), (4,))
    )
    result = trace_game(weights, zeros, 1, chance, ties)
    if result[8] < 1000:
        raise ValueError("Benchmark game too short")
    indices = np.linspace(0, result[8] - 1, 1000, dtype=int)
    boards, paid = result[0][indices].copy(), result[1][indices].copy()
    threshold, budget = plan["threshold"], plan["budget"]
    warm = time.perf_counter()
    action_values2(weights, boards[0], 0, paid[0])
    selective_values(weights, boards[0], 0, paid[0], threshold, budget)
    warm_seconds = time.perf_counter() - warm
    times = {"B": [], "C": []}
    nodes = {"B": [], "C": []}
    triggers = aborts = 0
    for i in range(len(boards)):
        for c in ("B", "C") if i % 2 == 0 else ("C", "B"):
            tick = time.perf_counter_ns()
            if c == "B":
                q, legal, count = action_values2(weights, boards[i], 0, paid[i])
            else:
                q, legal, count, trigger, abort = selective_values(
                    weights, boards[i], 0, paid[i], threshold, budget
                )
                triggers += int(trigger)
                aborts += int(abort)
                if count > budget:
                    raise ValueError("Budget exceeded")
            times[c].append(time.perf_counter_ns() - tick)
            nodes[c].append(int(count))
            if not legal.any() or not np.isfinite(q[legal]).all():
                raise ValueError("Invalid values")
    path = root / "positions.npz"
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            boards=boards,
            paid=paid,
            indices=indices,
            seed=seed,
            times_B=times["B"],
            times_C=times["C"],
            nodes_B=nodes["B"],
            nodes_C=nodes["C"],
        )
    out = {
        "seed": seed,
        "positions": len(boards),
        "model_sha256": model["sha256"],
        "positions_path": str(path),
        "positions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "threshold": threshold,
        "budget": budget,
        "B": metrics(times["B"]),
        "C": metrics(times["C"]),
        "nodes_B_mean": float(np.mean(nodes["B"])),
        "nodes_C_mean": float(np.mean(nodes["C"])),
        "triggers": triggers,
        "aborts": aborts,
        "warmup_seconds": warm_seconds,
        "rss_bytes": psutil.Process().memory_info().rss,
    }
    target = Path("artifacts/phase612/benchmark.json")
    with target.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
