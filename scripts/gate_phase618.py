"""Technical gate and independent feasibility benchmark; no evaluation seeds."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2, value_no_indices  # noqa: E402
from scripts.eval_phase616r import play_branch  # noqa: E402
from scripts.phase613_core import streams  # noqa: E402
from scripts.phase618_policy import ALPHAS, evaluate, mixed_weights  # noqa: E402
from scripts.train_phase616r import prefix  # noqa: E402


def main():
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    manifest = json.loads(Path("runs/phase616r-main/trained-models.json").read_text())
    rng = np.random.default_rng(260000000000000)
    start = time.perf_counter()
    checked = virtual = 0
    results, timings = [], []
    for i in range(5):
        model = plan["models"][str(i)]
        trained = manifest[i]
        for item in (model, trained):
            if hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Model hash mismatch")
        one, _ = load_checkpoint(model["path"])
        two, _ = load_checkpoint(trained["path"])
        before = [hashlib.sha256(w.tobytes()).hexdigest() for w in (one, two)]
        blends = [mixed_weights(one, two, alpha) for alpha in ALPHAS]
        for j in range(2000):
            board = rng.integers(0, 15 if j % 2 else 12, size=16, dtype=np.int8)
            board[rng.random(16) < .25] = 0
            board[0], board[1] = 1, 0
            if j == 0:
                board[:] = 0
                board[:2] = 11
            paid = bool(np.max(board) >= 11)
            u = float(rng.random())
            v1, v2 = value_no_indices(one, board), value_no_indices(two, board)
            for alpha, mixed in zip(ALPHAS, blends, strict=True):
                v = value_no_indices(mixed, board)
                if not np.isclose(v, (1-alpha)*v1+alpha*v2, rtol=1e-12, atol=1e-8):
                    raise ValueError("Value blend mismatch")
                action, q, legal, nodes = evaluate(one, mixed, board, paid, u)
                if alpha in (0, 1) or np.max(board) < 12:
                    base = one if alpha == 0 or np.max(board) < 12 else two
                    q0, legal0, nodes0 = action_values2(base, board, 0, paid)
                    if not (np.array_equal(q, q0) and np.array_equal(legal, legal0)
                            and nodes == nodes0 and action >= 0):
                        raise ValueError("Endpoint or stage mismatch")
            boards, _, _ = candidates(board)
            virtual += int(np.max(board) < 12 and any(np.max(b) >= 12 for b in boards))
            checked += 1
        # Four independent technical games per model, with the same recorded prefix.
        for j in range(4):
            seed = 260100000000000 + i*10+j
            t = time.perf_counter()
            p = prefix(one, seed, plan["threshold"], plan["node_budget"])
            chance, ties = streams(seed)
            branches = []
            if p["reached"] and not p["over"]:
                for w in blends:
                    branches.append(play_branch(w, p, chance, ties, plan))
                for endpoint, reference in ((0, one), (3, two)):
                    r = play_branch(reference, p, chance, ties, plan)
                    for key in ("actions", "board", "score", "over", "nodes"):
                        if branches[endpoint][key] != r[key]:
                            raise ValueError("Endpoint game differs")
            elapsed = time.perf_counter()-t
            timings.append(elapsed)
            results.append({"model": i, "seed": seed, "reached": p["reached"],
                            "prefix_steps": len(p["actions"]), "seconds": elapsed,
                            "branch_count": len(branches)})
        if before != [hashlib.sha256(w.tobytes()).hexdigest() for w in (one, two)]:
            raise ValueError("Source weights mutated")
    if checked != 10000 or not virtual:
        raise ValueError("Incomplete gate")
    out = {"boards": checked, "virtual_4096": virtual, "games": results,
           "games_seconds": sum(timings), "projected_2000_seconds": 100*sum(timings),
           "elapsed_seconds": time.perf_counter()-start,
           "rss_bytes": psutil.Process().memory_info().rss,
           "note": "Estimate includes endpoint replays, so is conservative; compile is included."}
    path = Path("artifacts/phase618/gate.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
