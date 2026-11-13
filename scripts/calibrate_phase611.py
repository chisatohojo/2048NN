"""Collect new-seed teacher positions and fix the 5% selective threshold."""

import hashlib
import json
import os
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import action_values_depth  # noqa: E402
from learning_2048_phase67.kernel import trace_game  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2, selective_values  # noqa: E402


def main():
    start = time.monotonic()
    root = Path("runs/phase611-calibration")
    root.mkdir(parents=True, exist_ok=False)
    sources = json.loads(Path("configs/phase610-plan.json").read_text())["teachers"]
    params = tuple(
        np.zeros(x, np.float32) for x in ((64, 21), (64,), (32, 64), (32,), (4, 32), (4,))
    )
    margins = []
    all_boards = []
    all_paid = []
    all_model = []
    files = []
    for i in range(5):
        w, _ = load_checkpoint(sources[str(i)]["path"])
        for j in range(4):
            if time.monotonic() - start > 300 or psutil.Process().memory_info().rss > 1073741824:
                raise RuntimeError("Calibration safety limit")
            seed = 121000000000000 + i * 1000 + j
            chance = np.random.default_rng(seed).random((4002, 2))
            ties = np.random.default_rng(seed + 2**40).random(4000)
            r = trace_game(w, params, 1, chance, ties)
            q = np.where(r[2], r[3], -np.inf)
            ordered = np.sort(q, axis=1)
            gap = ordered[:, -1] - ordered[:, -2]
            valid = np.isfinite(gap)
            margins.append(gap[valid])
            all_boards.append(r[0][valid])
            all_paid.append(r[1][valid])
            all_model.append(np.full(valid.sum(), i, np.int8))
            path = root / f"model-{i}-game-{j}.npz"
            with path.open("xb") as f:
                np.savez_compressed(f, boards=r[0], paid=r[1], mask=r[2], teacher=r[3], seed=seed)
            files.append(
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "seed": seed,
                    "steps": int(r[8]),
                }
            )
    gap = np.concatenate(margins)
    boards = np.concatenate(all_boards)
    paid = np.concatenate(all_paid)
    model = np.concatenate(all_model)
    threshold = float(np.quantile(gap, 0.05))
    selected = np.flatnonzero(gap <= threshold)
    sample = selected[np.linspace(0, len(selected) - 1, 50, dtype=int)]
    time_ns = []
    aborted = 0
    max_nodes = 0
    checks = 0
    models = [load_checkpoint(sources[str(i)]["path"])[0] for i in range(5)]
    selective_values(models[0], boards[0], 0, paid[0], threshold, 10000)
    for ix in sample:
        w = models[int(model[ix])]
        b = boards[ix]
        p = paid[ix]
        tick = time.perf_counter_ns()
        q, legal, nodes, trigger, abort = selective_values(w, b, 0, p, threshold, 10000)
        time_ns.append(time.perf_counter_ns() - tick)
        if not trigger or nodes > 10000:
            raise ValueError("Selective cap violated")
        aborted += int(abort)
        max_nodes = max(max_nodes, int(nodes))
        if abort:
            q2, _, _ = action_values2(w, b, 0, p)
            if not np.array_equal(q, q2):
                raise ValueError("Incomplete tree used")
        elif checks < 10:
            q3, mask, _ = action_values_depth(w, b, 0, p, 3)
            if not np.array_equal(mask, legal) or not np.allclose(
                q[mask], q3[mask], rtol=1e-12, atol=1e-10
            ):
                raise ValueError("Three-ply reference differs")
            checks += 1
    result = {
        "positions": len(gap),
        "games": files,
        "threshold": threshold,
        "quantile": 0.05,
        "rule": "gap <= threshold",
        "calibration_trigger_rate": float((gap <= threshold).mean()),
        "node_budget": 10000,
        "smoke_selected_positions": len(sample),
        "smoke_aborted": aborted,
        "smoke_max_nodes": max_nodes,
        "smoke_full_reference_checks": checks,
        "smoke_mean_ms": float(np.mean(time_ns) / 1e6),
        "elapsed_seconds": time.monotonic() - start,
        "rss_bytes": psutil.Process().memory_info().rss,
    }
    out = Path("artifacts/phase611/calibration.json")
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "games"}), flush=True)


if __name__ == "__main__":
    main()
