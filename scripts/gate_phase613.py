"""Replay old action sequences, checking search, moves, RNG and split state."""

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
from scripts.phase613_core import advance, initial, streams  # noqa: E402


def main():
    models = json.loads(Path("configs/phase612-preregistration.json").read_text())["teachers"]
    rows = []
    for i in range(5):
        w, _ = load_checkpoint(models[str(i)]["path"])
        chance, ties = streams(147000000000000 + i)
        old = play2(w, chance[:4002], ties[:4000], 0)
        long = advance(w, initial(chance), 0, False, 0, chance, ties, 4000)
        np.testing.assert_array_equal(old[7], long[3])
        board, paid, score = initial(chance), False, 0
        ranks = []
        for j, action in enumerate(old[7]):
            q, legal, _ = action_values2(w, board, 0, paid)
            assert choose(q, legal, ties[j]) == action
            boards, gains, _ = candidates(board)
            score += int(gains[action])
            paid = paid or np.max(boards[action]) >= 11
            board = spawn(boards[action], *chance[j + 2])
            ranks.append(int(np.max(board)))
        np.testing.assert_array_equal(board, long[0])
        np.testing.assert_array_equal(ranks, long[4])
        assert score == long[1] == old[0] and paid == long[2]
        rows.append({"model": i, "seed": 147000000000000 + i, "steps": old[2],
                     "score": score, "max_tile": 1 << int(np.max(board)),
                     "first": {str(1 << rank): next((j+1 for j, x in enumerate(ranks)
                                                     if x >= rank), None)
                               for rank in (11, 12, 13, 14)}})
    path = Path("artifacts/phase613/gate.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump({"games": rows, "all_action_q_board_score_first_match": True}, f, indent=2)
        f.write("\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
