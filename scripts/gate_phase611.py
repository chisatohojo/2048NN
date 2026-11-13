"""Read-only equivalence gate and warmed paired-position timing study."""

import hashlib
import json
import os
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import action_values_depth, play  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2, play2  # noqa: E402


@njit(cache=True)
def batch(weights, boards, paid, fast):
    total = 0
    for i in range(len(boards)):
        if fast:
            _, _, nodes = action_values2(weights, boards[i], 0, paid[i])
        else:
            _, _, nodes = action_values_depth(weights, boards[i], 0, paid[i], 2)
        total += nodes
    return total


def quantiles(values):
    x = np.asarray(values, dtype=float) / 1e6
    return {
        "mean_ms": float(x.mean()),
        "median_ms": float(np.median(x)),
        "p95_ms": float(np.quantile(x, 0.95)),
        "p99_ms": float(np.quantile(x, 0.99)),
        "moves_per_second": float(1000 / x.mean()),
    }


def main():
    path = Path("runs/phase610-main/data-0-train.npz")
    with np.load(path, allow_pickle=False) as f:
        boards, paid = f["boards"][:10000].copy(), f["paid"][:10000].copy()
    source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    source_plan = json.loads(Path("configs/phase610-plan.json").read_text())
    model_path = source_plan["teachers"]["0"]["path"]
    weights, _ = load_checkpoint(model_path)
    start = time.perf_counter()
    action_values_depth(weights, boards[0], 0, paid[0], 2)
    reference_initial = time.perf_counter() - start
    start = time.perf_counter()
    action_values2(weights, boards[0], 0, paid[0])
    fast_initial = time.perf_counter() - start
    max_error, nodes_max = 0.0, 0
    for i, board in enumerate(boards):
        old = action_values_depth(weights, board, 0, paid[i], 2)
        new = action_values2(weights, board, 0, paid[i])
        if not np.array_equal(old[1], new[1]) or old[2] != new[2]:
            raise ValueError("Mask or count differs")
        legal = old[1]
        error = float(np.max(np.abs(old[0][legal] - new[0][legal])))
        max_error = max(max_error, error)
        if not np.allclose(old[0][legal], new[0][legal], rtol=1e-12, atol=1e-10):
            raise ValueError("Value tolerance exceeded")
        for tie in (0.0, 0.25, 0.5, 0.999):
            if choose(old[0], legal, tie) != choose(new[0], legal, tie):
                raise ValueError("Action differs")
        nodes_max = max(nodes_max, old[2])
    extra = [
        np.array([13, 0, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6], np.int8),
        np.array([14, 13, 14, 13, 13, 14, 13, 14, 14, 13, 14, 13, 13, 14, 13, 14], np.int8),
        np.array([13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 0], np.int8),
    ]
    for board in extra:
        for goal in (0, 11, 12, 13):
            for p in (False, True):
                old = action_values_depth(weights, board, goal, p, 2)
                new = action_values2(weights, board, goal, p)
                if (
                    not np.array_equal(old[1], new[1])
                    or old[2] != new[2]
                    or not np.allclose(old[0][old[1]], new[0][new[1]], rtol=1e-12, atol=1e-10)
                ):
                    raise ValueError("High-tile or terminal case differs")
    games = []
    for i in range(5):
        model_path_i = source_plan["teachers"][str(i)]["path"]
        w, _ = load_checkpoint(model_path_i)
        seed = 119000000000000 + i
        chance = np.random.default_rng(seed).random((4002, 2))
        ties = np.random.default_rng(seed + 2**40).random(4000)
        old = play(w, chance, ties, 0, 2)
        new = play2(w, chance, ties, 0)
        if (
            old[0] != new[0]
            or old[1] != new[1]
            or old[2] != new[2]
            or old[3:6] != new[3:6]
            or old[9] != new[6]
            or not np.array_equal(old[10], new[7])
        ):
            raise ValueError("Full game differs")
        games.append({"model": i, "seed": seed, "score": int(old[0]), "steps": old[2]})
    times = {"reference": [], "optimized": []}
    for i in range(1000):
        for name, fn in (
            (("reference", action_values_depth), ("optimized", action_values2))
            if i % 2 == 0
            else (("optimized", action_values2), ("reference", action_values_depth))
        ):
            tick = time.perf_counter_ns()
            if name == "reference":
                fn(weights, boards[i], 0, paid[i], 2)
            else:
                fn(weights, boards[i], 0, paid[i])
            times[name].append(time.perf_counter_ns() - tick)
    batch(weights, boards[:2], paid[:2], False)
    batch(weights, boards[:2], paid[:2], True)
    batches = {}
    for fast in (False, True):
        tick = time.perf_counter_ns()
        num = batch(weights, boards[:1000], paid[:1000], fast)
        batches[str(fast)] = {"mean_ms": (time.perf_counter_ns() - tick) / 1e9, "nodes": int(num)}
    children = copies_reference = copies_fast = duplicates = legal_root = 0
    for board, p in zip(boards[:1000], paid[:1000], strict=True):
        moves, _, legal = candidates(board)
        seen = set()
        for a in np.flatnonzero(legal):
            legal_root += 1
            after = moves[a]
            empty = np.flatnonzero(after == 0)
            if len(empty):
                copies_fast += 1
                copies_reference += 2 * len(empty)
                for pos in empty:
                    for rank in (1, 2):
                        scratch = after.copy()
                        scratch[pos] = rank
                        key = (scratch.tobytes(), bool(p or np.max(after) >= 11))
                        duplicates += int(key in seen)
                        seen.add(key)
                        children += 1
    result = {
        "source_file": str(path),
        "source_sha256": source_sha,
        "positions": len(boards),
        "synthetic_high_terminal_cases": len(extra) * 8,
        "tolerance": {"absolute": 1e-10, "relative": 1e-12},
        "max_abs_error": max_error,
        "action_mismatches": 0,
        "max_nodes": nodes_max,
        "full_games": games,
        "benchmark_positions": 1000,
        "reference": quantiles(times["reference"]),
        "optimized": quantiles(times["optimized"]),
        "initial_reference_seconds": reference_initial,
        "initial_optimized_seconds": fast_initial,
        "compiled_batch_1000_seconds": batches,
        "profile": {
            "root_legal_actions": legal_root,
            "chance_child_nodes": children,
            "baseline_chance_board_copies": copies_reference,
            "optimized_chance_board_copies": copies_fast,
            "duplicate_chance_states_within_roots": duplicates,
            "cache": "not used",
            "cache_hit_rate": None,
            "allocation_note": "structural copy counts; native allocator bytes not instrumented",
        },
        "rss_bytes": psutil.Process().memory_info().rss,
    }
    out = Path("artifacts/phase611/gate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "positions",
                    "max_abs_error",
                    "action_mismatches",
                    "reference",
                    "optimized",
                    "profile",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
