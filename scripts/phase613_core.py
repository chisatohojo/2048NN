"""Long-game observation using the frozen Phase 6.12 search and random streams."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase610.expectimax_fast import action_values2


@njit(cache=True)
def advance(weights, board, score, paid, start, chance, ties, count):
    """Advance a bounded segment. Inputs contain no mutable RNG or model state."""
    board = board.copy()
    actions = np.empty(count, np.int8)
    max_ranks = np.empty(count, np.int8)
    empty = np.empty(count, np.int8)
    scores = np.empty(count, np.int64)
    # Save every newly reached high-tile board after the spawn.
    high = np.zeros((2, 16), np.int8)
    high_step = np.zeros(2, np.int64)
    high_score = np.zeros(2, np.int64)
    nodes = 0
    over = False
    for j in range(count):
        step = start + j
        q, legal, n = action_values2(weights, board, 0, paid)
        if not np.any(legal):
            raise ValueError("Cannot advance a terminal state")
        action = choose(q, legal, ties[step])
        actions[j] = action
        after, gains, _ = candidates(board)
        old_max = int(np.max(board))
        new_max = int(np.max(after[action]))
        score += gains[action]
        scores[j] = score
        paid = paid or new_max >= 11
        nodes += n
        board = spawn(after[action], chance[step + 2, 0], chance[step + 2, 1])
        max_ranks[j] = np.max(board)
        empty[j] = np.sum(board == 0)
        for k in range(2):
            rank = 13 + k
            if old_max < rank and new_max >= rank:
                high[k] = board
                high_step[k] = step + 1
                high_score[k] = score
        _, _, legal_next = candidates(board)
        over = not np.any(legal_next)
        if over:
            return (board, score, paid, actions[: j + 1], max_ranks[: j + 1],
                    empty[: j + 1], high, high_step, high_score, scores[: j + 1], nodes, over)
    return (board, score, paid, actions, max_ranks, empty, high, high_step, high_score,
            scores, nodes, over)


def streams(seed, limit=12000):
    """Identical prefix to Phase 6.12, with independent indexed tie stream."""
    return (np.random.default_rng(seed).random((limit + 2, 2)),
            np.random.default_rng(seed + 2**40).random(limit))


def initial(chance):
    board = np.zeros(16, np.int8)
    return spawn(spawn(board, *chance[0]), *chance[1])
