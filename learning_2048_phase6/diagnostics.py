"""Before-milestone board features; read-only replay using the continuation policy."""

import numpy as np
from numba import njit

from learning_2048_phase6 import kernel
from learning_2048_phase14 import kernel as original


@njit(cache=True)
def trace(weights, chance, ties):
    board = np.zeros(16, np.int8)
    board = original.spawn(board, chance[0, 0], chance[0, 1])
    board = original.spawn(board, chance[1, 0], chance[1, 1])
    paid2048 = paid4096 = False
    # empty cells, number of 1024, number of 2048, largest position before each milestone
    before2048 = np.full(4, -1, np.int64)
    before4096 = np.full(4, -1, np.int64)
    score = 0
    for step in range(len(ties)):
        boards, gains, legal = kernel.candidates(board)
        q = kernel.action_values(weights, board, boards, gains, legal, 0, paid2048, paid4096, 0)
        action = original.choose(q, legal, ties[step])
        after = boards[action]
        maximum = int(np.max(after))
        if not paid2048 and maximum >= 11:
            before2048[:] = (
                np.sum(board == 0),
                np.sum(board == 10),
                np.sum(board == 11),
                np.argmax(board),
            )
            paid2048 = True
        if not paid4096 and maximum >= 12:
            before4096[:] = (
                np.sum(board == 0),
                np.sum(board == 10),
                np.sum(board == 11),
                np.argmax(board),
            )
            paid4096 = True
        score += gains[action]
        board = original.spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        _, _, legal_next = kernel.candidates(board)
        if not legal_next.any() or step + 1 == len(ties):
            return score, int(np.max(board)), step + 1, before2048, before4096
    raise RuntimeError("Unreachable")


def before_milestones(weights, seed, max_steps=4000):
    chance = np.random.default_rng(seed).random((max_steps + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(max_steps)
    score, maximum, steps, before2048, before4096 = trace(weights, chance, ties)
    return {
        "score": int(score),
        "max_tile": 1 << int(maximum),
        "steps": int(steps),
        "before2048": before2048.tolist(),
        "before4096": before4096.tolist(),
    }
