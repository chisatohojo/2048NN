"""Frozen two-ply Expectimax with one leaf-only post-4096 empty-space term."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose
from learning_2048_phase610.expectimax_fast import action_values2, value_no_indices

COEFFICIENT = 100
EMPTY_CAP = 4


@njit(cache=True)
def leaf_value(weights, after, enabled):
    """Afterstate before its spawn. Natural terminal value remains zero."""
    empty = int(np.sum(after == 0))
    if empty == 0:
        _, _, legal = candidates(after)
        if not np.any(legal):
            return 0.0
    correction = COEFFICIENT * min(empty, EMPTY_CAP) if enabled else 0
    return value_no_indices(weights, after) + correction


@njit(cache=True)
def max_one(weights, board, goal, paid, enabled):
    after, gains, legal = candidates(board)
    if not np.any(legal):
        return 0.0
    best = -np.inf
    for action in range(4):
        if legal[action]:
            maximum = int(np.max(after[action]))
            extra = 4096 if not paid and maximum >= 11 else 0
            reached = goal > 0 and maximum >= goal
            value = (
                gains[action]
                + extra
                + (0.0 if reached else leaf_value(weights, after[action], enabled))
            )
            if not np.isfinite(value) or abs(value) > 1e8:
                raise FloatingPointError("Nonfinite or extreme predicted return")
            best = max(best, value)
    return best


@njit(cache=True)
def chance_one(weights, after, goal, paid, enabled):
    empty = np.flatnonzero(after == 0)
    if len(empty) == 0:
        return max_one(weights, after, goal, paid, enabled), 1
    expected = 0.0
    nodes = 0
    scratch = after.copy()
    for pos in empty:
        for rank, probability in ((1, 0.9), (2, 0.1)):
            scratch[pos] = rank
            expected += probability / len(empty) * max_one(weights, scratch, goal, paid, enabled)
            nodes += 1
        scratch[pos] = 0
    return expected, nodes


@njit(cache=True)
def adjusted_values2(weights, board, goal, paid, enabled):
    """The flag is fixed at the real root and never inferred at virtual nodes."""
    after, gains, legal = candidates(board)
    q = np.full(4, -np.inf)
    nodes = 1
    for action in range(4):
        if legal[action]:
            maximum = int(np.max(after[action]))
            reward = gains[action] + (4096 if not paid and maximum >= 11 else 0)
            if goal > 0 and maximum >= goal:
                q[action] = reward
                continue
            future, count = chance_one(weights, after[action], goal, paid or maximum >= 11, enabled)
            q[action] = reward + future
            nodes += count
    return q, legal, nodes


@njit(cache=True)
def values(weights, board, paid, condition_b):
    # Actual maximum never decreases, so this is equivalent to a persistent arrival flag.
    enabled = condition_b and np.max(board) >= 12
    if not enabled:
        return action_values2(weights, board, 0, paid)
    return adjusted_values2(weights, board, 0, paid, True)


@njit(cache=True)
def decision(weights, board, paid, uniform, condition_b):
    q, legal, nodes = values(weights, board, paid, condition_b)
    action = choose(q, legal, uniform) if np.any(legal) else -1
    return action, q, legal, nodes
