"""Fixed one- and two-move search with exact spawn probabilities."""

import numpy as np
from numba import njit

from learning_2048.afterstate.value import predict
from learning_2048_phase6.kernel import candidates

SCALE = 1024


@njit(cache=True)
def next_choices(boards):
    after = np.empty((len(boards), 4, 16), dtype=np.int8)
    score = np.empty((len(boards), 4), dtype=np.int64)
    mask = np.empty((len(boards), 4), dtype=np.bool_)
    for i, board in enumerate(boards):
        after[i], score[i], mask[i] = candidates(board)
    return after, score, mask


@njit(cache=True)
def spawn_tree(after, legal):
    # One row per chance outcome. Degenerate full afterstates carry probability 1.
    boards = np.empty((128, 16), dtype=np.int8)
    parents = np.empty(128, dtype=np.int64)
    probabilities = np.empty(128, dtype=np.float64)
    n = 0
    for action in range(4):
        if not legal[action]:
            continue
        empties = np.flatnonzero(after[action] == 0)
        if len(empties) == 0:
            boards[n] = after[action]
            parents[n] = action
            probabilities[n] = 1
            n += 1
        for cell in empties:
            for rank, probability in ((1, 0.9), (2, 0.1)):
                boards[n] = after[action]
                boards[n, cell] = rank
                parents[n] = action
                probabilities[n] = probability / len(empties)
                n += 1
    return boards[:n], parents[:n], probabilities[:n]


def greedy(choices, parameters):
    after, reward, legal = choices
    q = np.full(4, -np.inf)
    if legal.any():
        q[legal] = reward[legal] / SCALE + predict(after[legal], parameters)
    return q


def two_move(choices, parameters):
    after, reward, legal = choices
    boards, parents, probabilities = spawn_tree(after, legal)
    result = np.full(4, -np.inf)
    if not len(boards):
        return result, 1, 0
    leaves, gains, child_legal = next_choices(boards)
    values = np.full(child_legal.shape, -np.inf)
    num_leaves = int(np.count_nonzero(child_legal))
    if num_leaves:
        values[child_legal] = gains[child_legal] / SCALE + predict(leaves[child_legal], parameters)
    best = np.where(child_legal.any(axis=1), values.max(axis=1), 0)
    expectation = np.bincount(parents, weights=probabilities * best, minlength=4)
    result[legal] = reward[legal] / SCALE + expectation[legal]
    return result, 1 + len(boards), num_leaves


def action_values(board, parameters, depth):
    choices = candidates(board)
    mask = choices[2]
    if depth == 1:
        return greedy(choices, parameters), mask, 1, int(mask.sum())
    if depth == 2:
        q, nodes, leaves = two_move(choices, parameters)
        return q, mask, nodes, leaves
    raise ValueError("Unsupported search depth")


def choose(q, mask):
    if not mask.any():
        return None
    if not np.isfinite(q[mask]).all():
        raise FloatingPointError("Non-finite legal action value")
    return int(np.argmax(np.where(mask, q, -np.inf)))
