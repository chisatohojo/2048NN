"""Audit existing TD target versus two-ply actions; no learning or evaluation."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.kernel import action_values  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402


def main():
    start = time.perf_counter()
    plan = json.loads(Path("configs/phase614-plan.json").read_text())
    findings = []
    for i in range(5):
        item = plan["models"][str(i)]
        path = Path(item["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Model hash mismatch")
        weights, _ = load_checkpoint(path)
        weight_hash = hashlib.sha256(weights.tobytes()).hexdigest()
        found = None
        scanned = 0
        for game in range(20):
            seed = 160000000000000+100*i+game
            chance, ties = streams(seed)
            board, paid = initial(chance), False
            for step in range(12000):
                boards, gains, legal = candidates(board)
                if not legal.any():
                    break
                q1 = action_values(weights, board, boards, gains, legal, 0, paid, paid, 0)
                q2, legal2, _ = action_values2(weights, board, 0, paid)
                if not np.array_equal(legal, legal2):
                    raise ValueError("Legal moves disagree")
                a1, a2 = int(choose(q1, legal, ties[step])), int(choose(q2, legal2, ties[step]))
                if int(np.max(board)) >= 12:
                    scanned += 1
                    if q1[a2] < np.max(q1):
                        found = {"model": i, "seed": seed, "step": step,
                            "board_ranks": board.tolist(), "paid2048": bool(paid),
                            "legal": legal.tolist(), "one_step_action": a1,
                            "two_step_action": a2,
                            "one_step_target": float(np.max(q1)),
                            "one_step_value_of_two_step_action": float(q1[a2]),
                            "gap": float(np.max(q1)-q1[a2]),
                            "one_step_values": [float(q1[a]) if legal[a] else None
                                                for a in range(4)],
                            "two_step_values": [float(q2[a]) if legal[a] else None
                                                for a in range(4)],
                            "high_states_scanned": scanned}
                        break
                after = boards[a2]
                paid = paid or int(np.max(after)) >= 11
                board = spawn(after, *chance[step+2])
            if found is not None:
                break
        if hashlib.sha256(weights.tobytes()).hexdigest() != weight_hash:
            raise ValueError("Weights changed during audit")
        if found is None:
            raise RuntimeError("No diagnostic mismatch observed within fixed technical budget")
        findings.append(found)
    result = {"technical_seed_base": 160000000000000, "models": findings,
              "elapsed_seconds": time.perf_counter()-start, "training": False,
              "interpretation": "Existing one-step greedy bootstrap differs from 2-ply policy; "
                  "off-policy TD is mathematically possible but is not on-policy 2-ply TD."}
    target = Path("artifacts/phase616/td-audit.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
