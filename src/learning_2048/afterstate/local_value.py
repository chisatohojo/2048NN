"""Order-preserving, shared local features for an FP32 afterstate value."""

import numpy as np
from numba import njit

from learning_2048.afterstate.value import MAX_VALUE
from learning_2048.gen2.network import DTYPE

PATTERNS = np.array(
    [(i, i + 1, i + 4, i + 5) for r in range(3) for c in range(3) for i in (4 * r + c,)]
    + [tuple(range(i, i + 4)) for i in (0, 4, 8, 12)]
    + [tuple(range(c, c + 16, 4)) for c in range(4)],
    dtype=np.int64,
)
PATTERNS.setflags(write=False)
WIDTHS = ((72, 16), (272, 64), (64, 1))
SHAPES = tuple(shape for pair in WIDTHS for shape in (pair, (pair[1],)))
PARAMETERS = 18_705


def initialize(seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for fan_in, fan_out in WIDTHS:
        limit = np.sqrt(6 / (fan_in + fan_out))
        blocks.extend(
            (rng.uniform(-limit, limit, (fan_in, fan_out)).astype(DTYPE), np.zeros(fan_out, DTYPE))
        )
    return pack(blocks)


def pack(parameters):
    if tuple(a.shape for a in parameters) != SHAPES:
        raise ValueError("Invalid local afterstate parameter shapes")
    if any(a.dtype != DTYPE or not np.isfinite(a).all() for a in parameters):
        raise FloatingPointError("Local afterstate weights must be finite FP32")
    return b"".join(a.tobytes() for a in parameters)


def unpack(raw):
    if not isinstance(raw, bytes) or len(raw) != PARAMETERS * DTYPE.itemsize:
        raise ValueError("Invalid local afterstate parameter size")
    flat = np.frombuffer(raw, dtype=DTYPE)
    if not np.isfinite(flat).all():
        raise FloatingPointError("Non-finite local afterstate weights")
    blocks = []
    offset = 0
    for shape in SHAPES:
        count = int(np.prod(shape))
        blocks.append(flat[offset : offset + count].reshape(shape))
        offset += count
    return tuple(blocks)


@njit(cache=True)
def first_layer(boards, weights, bias):
    hidden = np.empty((len(boards), 17, 16), dtype=np.float32)
    for i, board in enumerate(boards):
        for window, cells in enumerate(PATTERNS):
            for j in range(16):
                hidden[i, window, j] = bias[j]
            for position, cell in enumerate(cells):
                offset = position * 18 + min(17, int(board[cell]))
                for j in range(16):
                    hidden[i, window, j] += weights[offset, j]
    return hidden


def predict(boards, parameters):
    w1, b1, w2, b2, w3, b3 = parameters
    first = np.tanh(first_layer(boards, w1, b1)).reshape(len(boards), 272)
    second = np.tanh(first @ w2 + b2)
    values = (second @ w3 + b3).reshape(-1)
    if not np.isfinite(values).all() or np.any(np.abs(values) > MAX_VALUE):
        raise FloatingPointError("Non-finite or extreme local afterstate value")
    return values
