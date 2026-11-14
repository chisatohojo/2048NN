"""Replay technical 4096 checkpoints with exact chance and tie streams."""

import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2, play2  # noqa: E402
from scripts.experiment_phase613 import rng_state  # noqa: E402
from scripts.experiment_phase614 import new_game, run_segment  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402


def main():
    plan = json.loads(Path("configs/phase611-plan.json").read_text())
    smoke = json.loads(Path("artifacts/phase614/smoke.json").read_text())["games"]
    checked = []
    for item in [r for r in smoke if r["reached_4096"]][:5]:
        w, _ = load_checkpoint(plan["teachers"][str(item["model"])]["path"])
        seed = item["seed"]
        chance, ties = streams(seed)
        p = new_game(initial(chance))
        while not p["reached"] and not p["over"]:
            p = run_segment(p, w, chance, ties, False, True, plan["threshold"], plan["budget"])
        board, score, paid = initial(chance), 0, False
        for j, action in enumerate(p["actions"]):
            q, legal, _ = action_values2(w, board, 0, paid)
            assert choose(q, legal, ties[j]) == action
            boards, gains, _ = candidates(board)
            score += int(gains[action])
            paid = paid or np.max(boards[action]) >= 11
            board = spawn(boards[action], *chance[j+2])
        assert board.tolist() == p["board"] and score == p["score"] and paid == p["paid"]
        step = len(p["actions"])
        rng = np.random.default_rng()
        rng.bit_generator.state = rng_state(seed, 2*(step+2))
        np.testing.assert_array_equal(rng.random(2), chance[step+2])
        rng.bit_generator.state = rng_state(seed+2**40, step)
        assert rng.random() == ties[step]
        ref = play2(w, chance, ties, 0)
        resumed = new_game(p["board"], p["score"], p["paid"], step)
        resumed["over"] = p["over"]
        while not resumed["over"] and step+len(resumed["actions"]) < 12000:
            resumed = run_segment(resumed, w, chance, ties, False, False,
                                  plan["threshold"], plan["budget"])
        np.testing.assert_array_equal(p["actions"]+resumed["actions"], ref[7])
        assert resumed["score"] == ref[0]
        checked.append({"seed": seed, "model": item["model"], "arrival_step": step,
                        "final_step": int(ref[2]), "score": int(ref[0])})
    if len(checked) != 5:
        raise ValueError("Insufficient 4096 technical states")
    with Path("artifacts/phase614/gate.json").open("x", encoding="utf-8") as f:
        json.dump({"games": checked, "replay_and_rng_match": True}, f, indent=2)
        f.write("\n")
    print(json.dumps(checked))


if __name__ == "__main__":
    main()
