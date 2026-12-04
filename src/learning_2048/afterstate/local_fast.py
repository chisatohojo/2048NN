"""Opt-in local inference with register accumulation in the original FP32 order."""

import numpy as np
from numba import njit

from learning_2048.afterstate.local_value import PATTERNS
from learning_2048.afterstate.search import SCALE, next_choices, spawn_tree
from learning_2048.afterstate.value import MAX_VALUE

IMPLEMENTATION = "phase719-ordered-local-v1"


@njit(cache=True)
def pattern_ids(boards):
    ids = np.empty((len(boards), 17, 4), np.int64)
    for i, board in enumerate(boards):
        for window, cells in enumerate(PATTERNS):
            for position, cell in enumerate(cells):
                ids[i, window, position] = position * 18 + min(17, int(board[cell]))
    return ids


@njit(cache=True)
def first_layer(boards, weights, bias):
    hidden = np.empty((len(boards), 17, 16), np.float32)
    for i, board in enumerate(boards):
        for window, cells in enumerate(PATTERNS):
            a = min(17, int(board[cells[0]]))
            b = 18 + min(17, int(board[cells[1]]))
            c = 36 + min(17, int(board[cells[2]]))
            d = 54 + min(17, int(board[cells[3]]))
            for j in range(16):
                value = bias[j] + weights[a, j]
                value = value + weights[b, j]
                value = value + weights[c, j]
                hidden[i, window, j] = value + weights[d, j]
    return hidden


def predict(boards, parameters):
    w1, b1, w2, b2, w3, b3 = parameters
    first = np.tanh(first_layer(boards, w1, b1)).reshape(len(boards), 272)
    second = np.tanh(first @ w2 + b2)
    values = (second @ w3 + b3).reshape(-1)
    if not np.isfinite(values).all() or np.any(np.abs(values) > MAX_VALUE):
        raise FloatingPointError("Non-finite or extreme local afterstate value")
    return values


def search(choices, parameters, depth):
    after, reward, legal = choices
    q = np.full(4, -np.inf)
    if depth == 1:
        if legal.any():
            q[legal] = reward[legal] / SCALE + predict(after[legal], parameters)
        return q, 1, int(legal.sum())
    if depth != 2:
        raise ValueError("Unsupported search depth")
    spawned, roots, probabilities = spawn_tree(after, legal)
    if not len(spawned):
        return q, 1, 0
    leaves, gains, mask = next_choices(spawned)
    values = np.full(mask.shape, -np.inf)
    count = int(mask.sum())
    if count:
        values[mask] = gains[mask] / SCALE + predict(leaves[mask], parameters)
    best = np.where(mask.any(axis=1), values.max(axis=1), 0)
    expected = np.bincount(roots, weights=probabilities * best, minlength=4)
    q[legal] = reward[legal] / SCALE + expected[legal]
    return q, 1 + len(spawned), count
