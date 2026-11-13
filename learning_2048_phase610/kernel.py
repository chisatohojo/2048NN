"""Frozen one-step policy plus unconstrained or smooth bounded correction."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase64.expectimax import action_values_depth
from learning_2048_phase66.kernel import student_values


@njit(cache=True)
def values(weights, board, paid, params, bounded):
    q, legal, _ = action_values_depth(weights, board, 0, paid, 1)
    raw = student_values(board, paid, legal, *params)
    delta = np.zeros(4, np.float64)
    for a in range(4):
        if legal[a]:
            z = 1024.0 * raw[a]
            delta[a] = 100.0 * np.tanh(z / 100.0) if bounded else z
            q[a] += delta[a]
            if not np.isfinite(q[a]) or abs(q[a]) > 1e8:
                raise FloatingPointError("Nonfinite or extreme residual value")
    return q, legal, delta


@njit(cache=True)
def play(weights, params, chance, ties, mode):
    n = len(ties)
    boards = np.empty((n, 16), np.int8)
    paids = np.empty(n, np.bool_)
    actions = np.empty(n, np.int8)
    board = np.zeros(16, np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    paid, score = False, 0
    for i in range(n):
        if mode >= 2:
            q, legal, _ = action_values_depth(weights, board, 0, paid, mode - 1)
        else:
            q, legal, _ = values(weights, board, paid, params, mode == 1)
        action = choose(q, legal, ties[i])
        if not legal[action]:
            raise ValueError("Illegal action")
        boards[i], paids[i], actions[i] = board, paid, action
        after, gain, _ = candidates(board)
        score += gain[action]
        paid = paid or np.max(after[action]) >= 11
        board = spawn(after[action], chance[i + 2, 0], chance[i + 2, 1])
        _, _, nxt = candidates(board)
        over = not np.any(nxt)
        if over or i + 1 == n:
            return (
                score,
                int(np.max(board)),
                i + 1,
                over,
                boards[: i + 1],
                paids[: i + 1],
                actions[: i + 1],
            )
    raise RuntimeError("Unreachable")
