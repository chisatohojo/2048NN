"""Replay B trajectories to compare both policies on the same visited states."""

import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.kernel import value  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2  # noqa: E402
from scripts.phase613_core import streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402


@njit(cache=True)
def replay(one, two, board, actions, chance, ties, start):
    board = board.copy()
    changed, total, value_sum, value_abs = 0, 0, 0.0, 0.0
    for j in range(len(actions)):
        q1, legal, _ = action_values2(one, board, 0, True)
        q2, legal2, _ = action_values2(two, board, 0, True)
        if not np.array_equal(legal, legal2):
            raise ValueError("Legal mask mismatch")
        a1 = choose(q1, legal, ties[start+j])
        a2 = choose(q2, legal2, ties[start+j])
        if a2 != actions[j]:
            raise ValueError("Recorded B action mismatch")
        changed += int(a1 != a2)
        boards, _, _ = candidates(board)
        after = boards[a2]
        difference = value(two, after)-value(one, after)
        value_sum += difference
        value_abs += abs(difference)
        board = spawn(after, chance[start+j+2, 0], chance[start+j+2, 1])
        total += 1
    return changed, total, value_sum, value_abs, board


def main():
    start = time.perf_counter()
    root = Path("runs/phase616r-main")
    if (root / "active.lock").exists():
        raise RuntimeError("Experiment active")
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    models = []
    for i in range(5):
        a, _ = load_checkpoint(plan["models"][str(i)]["path"])
        b, _ = load_checkpoint(root / "train" / f"model-{i}-batch-29.npz")
        models.append((a, b))
    counts = [{"changed": 0, "moves": 0, "value_sum": 0.0, "value_abs": 0.0}
              for _ in range(5)]
    arrivals = 0
    for _, record in Store(root / "evaluation" / "records").iter_records():
        p = record["result"]["prefix"]
        if not p["reached"]:
            continue
        arrivals += 1
        b = record["result"]["branches"]["B"]
        chance, ties = streams(record["seed"])
        i = record["model"]
        changed, total, v, av, board = replay(models[i][0], models[i][1],
            np.array(p["board"], np.int8), np.array(b["actions"], np.int8), chance, ties,
            len(p["actions"]))
        if board.tolist() != b["board"]:
            raise ValueError("B replay board mismatch")
        counts[i]["changed"] += int(changed)
        counts[i]["moves"] += int(total)
        counts[i]["value_sum"] += float(v)
        counts[i]["value_abs"] += float(av)
    for row in counts:
        row["action_change_rate"] = row["changed"]/row["moves"] if row["moves"] else None
        row["mean_value_change"] = row["value_sum"]/row["moves"] if row["moves"] else None
        row["mean_abs_value_change"] = row["value_abs"]/row["moves"] if row["moves"] else None
    out = {"models": counts, "arrivals": arrivals, "seconds": time.perf_counter()-start,
           "note": "Reference and learned decisions compared on B-visited actual boards; "
                   "counts within games are correlated."}
    target = Path("artifacts/phase616r/decision-diagnostics.json")
    payload = json.dumps(out, indent=2, allow_nan=False)+"\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing diagnostics differ")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
