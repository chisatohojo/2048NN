"""Canonical FP32 MLP and batch inference over the existing one-hot encoding."""

import hashlib
import operator

import numpy as np
from numba import njit

from learning_2048.gen2.network import DTYPE, active_features

WIDTHS = (288, 64, 32, 1)
SHAPES = ((288, 64), (64,), (64, 32), (32,), (32, 1), (1,))
PARAMETERS = 20_609
BYTES = PARAMETERS * 4
MAX_VALUE = 10_000


def initialize(seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for fan_in, fan_out in zip(WIDTHS[:-1], WIDTHS[1:], strict=True):
        limit = np.sqrt(6 / (fan_in + fan_out))
        blocks += [
            rng.uniform(-limit, limit, (fan_in, fan_out)).astype(DTYPE),
            np.zeros(fan_out, DTYPE),
        ]
    return pack(blocks)


def pack(parameters):
    if tuple(a.shape for a in parameters) != SHAPES:
        raise ValueError("Invalid afterstate parameter shapes")
    if any(not np.isfinite(a).all() for a in parameters):
        raise FloatingPointError("Non-finite weights")
    return b"".join(a.astype(DTYPE, copy=False).tobytes() for a in parameters)


def unpack(raw):
    if not isinstance(raw, bytes) or len(raw) != BYTES:
        raise ValueError("Invalid afterstate parameter size")
    flat = np.frombuffer(raw, dtype=DTYPE)
    if not np.isfinite(flat).all():
        raise FloatingPointError("Non-finite weights")
    blocks = []
    offset = 0
    for shape in SHAPES:
        count = int(np.prod(shape))
        blocks.append(flat[offset : offset + count].reshape(shape))
        offset += count
    return tuple(blocks)


def checksum(weights):
    return hashlib.sha256(weights).hexdigest()


def ranks(board):
    active_features(board)  # Validate shape, empty cells and powers of two.
    row = [max(0, operator.index(tile).bit_length() - 1) for tile in board]
    if max(row) > 62:
        raise ValueError("Tile outside the game score domain")
    return np.array(row, dtype=np.int8)


def tiles(board):
    return [1 << int(rank) if rank else 0 for rank in board]


@njit(cache=True)
def feature_batch(boards):
    indices = np.empty((len(boards), 16), dtype=np.int64)
    for i, board in enumerate(boards):
        for cell, rank in enumerate(board):
            indices[i, cell] = cell * 18 + min(17, int(rank))
    return indices


@njit(cache=True)
def first_layer(boards, weights, bias):
    hidden = np.empty((len(boards), 64), dtype=np.float32)
    for i, board in enumerate(boards):
        for j in range(64):
            hidden[i, j] = bias[j]
        for cell, rank in enumerate(board):
            offset = cell * 18 + min(17, int(rank))
            for j in range(64):
                hidden[i, j] += weights[offset, j]
    return hidden


def predict(boards, parameters):
    w1, b1, w2, b2, w3, b3 = parameters
    first = np.tanh(first_layer(boards, w1, b1))
    second = np.tanh(first @ w2 + b2)
    values = (second @ w3 + b3).reshape(-1)
    if not np.isfinite(values).all() or np.any(np.abs(values) > MAX_VALUE):
        raise FloatingPointError("Non-finite or extreme afterstate value")
    return values
