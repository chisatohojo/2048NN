"""Technical equivalence on synthetic boards and independent full games."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase61.two_stage import TwoStagePolicy  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2, play2  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402


def main():
    start = time.perf_counter()
    plan = json.loads(Path("configs/phase614-plan.json").read_text())
    rng = np.random.default_rng(161000000000000)
    boards_checked, stages, virtual = 0, [0, 0], 0
    results = []
    for i in range(5):
        item = plan["models"][str(i)]
        if hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Model changed")
        w, _ = load_checkpoint(item["path"])
        before = hashlib.sha256(w.tobytes()).hexdigest()
        policy = TwoStagePolicy(w)
        if policy.stage1_sha256 != hashlib.sha256(policy.stage2.tobytes()).hexdigest():
            raise ValueError("Initial stage weights differ")
        for j in range(2000):
            high = 12 if j % 2 == 0 else 15
            board = rng.integers(0, high, size=16, dtype=np.int8)
            board[rng.random(16) < 0.25] = 0
            board[0], board[1] = 1, 0  # Guarantee at least one legal move.
            if j == 0:
                board[:] = 0
                board[:2] = 11
            paid = bool(np.max(board) >= 11)
            base_q, base_legal, base_nodes = action_values2(w, board, 0, paid)
            if not base_legal.any():
                raise ValueError("Synthetic gate sampled terminal board")
            q, legal, nodes, stage = policy.evaluate(board, paid2048=paid)
            if not (np.array_equal(q, base_q) and np.array_equal(legal, base_legal)
                    and nodes == base_nodes):
                raise ValueError("Initial two-stage value mismatch")
            u = float(rng.random())
            action, _, _, _, _ = policy.choose(board, paid2048=paid, uniform=u)
            if action != int(choose(base_q, base_legal, u)):
                raise ValueError("Initial action mismatch")
            boards, _, _ = candidates(board)
            virtual += int(np.max(board) < 12 and any(np.max(b) >= 12 for b in boards))
            stages[stage-1] += 1
            boards_checked += 1
        seed = 161100000000000+i
        chance, ties = streams(seed, 4000)
        reference = play2(w, chance, ties, 0)
        altered = TwoStagePolicy(w)
        altered.stage2 += np.float32(100)
        board, score, paid, actions, changed_prefix_checks = initial(chance), 0, False, [], 0
        for step in range(reference[2]):
            action, q, legal, nodes, stage = policy.choose(board, paid2048=paid, uniform=ties[step])
            if stage == 1:
                a2, q2, l2, n2, s2 = altered.choose(board, paid2048=paid, uniform=ties[step])
                if (a2 != action or s2 != 1 or nodes != n2 or not np.array_equal(q, q2)
                        or not np.array_equal(legal, l2)):
                    raise ValueError("Changed Stage 2 affected pre-4096 inference")
                changed_prefix_checks += 1
            actions.append(action)
            boards, gains, _ = candidates(board)
            score += int(gains[action])
            paid = paid or int(np.max(boards[action])) >= 11
            board = spawn(boards[action], *chance[step+2])
        if not np.array_equal(actions, reference[7]) or score != reference[0]:
            raise ValueError("Full game differs from frozen two-ply")
        if hashlib.sha256(w.tobytes()).hexdigest() != before:
            raise ValueError("Source weights changed")
        results.append({"model": i, "seed": seed, "steps": len(actions), "score": score,
                        "max_tile": 1 << int(np.max(board)),
                        "pre_4096_checks_with_changed_stage2": changed_prefix_checks})
    if boards_checked != 10000 or virtual == 0:
        raise ValueError("Board gate incomplete")
    out = {"synthetic_boards": boards_checked, "stage_counts": stages,
           "virtual_4096_boards": virtual, "games": results,
           "elapsed_seconds": time.perf_counter()-start,
           "rss_bytes": psutil.Process().memory_info().rss,
           "training": False, "evaluation": False}
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/phase616/inference-gate.json")
    with target.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
