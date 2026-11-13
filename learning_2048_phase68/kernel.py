"""Residual inference, preserving the existing one-step values and tie handling."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase64.expectimax import action_values_depth
from learning_2048_phase66.kernel import student_values

SCALE = 1024.0


@njit(cache=True)
def residual_values(weights, board, paid, params):
    base, legal, _ = action_values_depth(weights, board, 0, paid, 1)
    delta = student_values(board, paid, legal, *params)
    for action in range(4):
        if legal[action]:
            base[action] += SCALE * delta[action]
            if not np.isfinite(base[action]) or abs(base[action]) > 1e8:
                raise FloatingPointError("Invalid residual action value")
    return base, legal


@njit(cache=True)
def labels(weights, boards, paid, ties):
    n = len(boards)
    base = np.zeros((n, 4), np.float64)
    teacher = np.zeros((n, 4), np.float64)
    masks = np.empty((n, 4), np.bool_)
    actions = np.empty(n, np.int8)
    for i in range(n):
        b, legal, _ = action_values_depth(weights, boards[i], 0, paid[i], 1)
        t, other, _ = action_values_depth(weights, boards[i], 0, paid[i], 2)
        if not np.any(legal) or not np.all(legal == other):
            raise ValueError("Unexpected legal mask")
        for a in range(4):
            if legal[a]:
                if not np.isfinite(b[a]) or not np.isfinite(t[a]):
                    raise FloatingPointError("Invalid Q value")
                base[i, a], teacher[i, a] = b[a], t[a]
        masks[i] = legal
        actions[i] = choose(t, legal, ties[i])
    return base, teacher, masks, actions


@njit(cache=True)
def play(weights, params, chance, ties, depth=0, collect=False):
    n = len(ties)
    boards = np.empty((n, 16), np.int8)
    paids = np.empty(n, np.bool_)
    actions = np.empty(n, np.int8)
    board = np.zeros(16, np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    paid = False
    score = 0
    for i in range(n):
        if depth:
            q, legal, _ = action_values_depth(weights, board, 0, paid, depth)
        else:
            q, legal = residual_values(weights, board, paid, params)
        action = choose(q, legal, ties[i])
        if not legal[action]:
            raise ValueError("Illegal action")
        boards[i], paids[i], actions[i] = board, paid, action
        after, gains, _ = candidates(board)
        score += gains[action]
        paid = paid or np.max(after[action]) >= 11
        board = spawn(after[action], chance[i + 2, 0], chance[i + 2, 1])
        _, _, nxt = candidates(board)
        over = not np.any(nxt)
        if over or i + 1 == n:
            if collect:
                return (
                    score,
                    int(np.max(board)),
                    i + 1,
                    over,
                    boards[: i + 1],
                    paids[: i + 1],
                    actions[: i + 1],
                )
            return score, int(np.max(board)), i + 1, over, boards[:0], paids[:0], actions[: i + 1]
    raise RuntimeError("Unreachable")
