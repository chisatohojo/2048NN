"""Fixed MLP with immutable, canonical little-endian FP32 genomes."""

import hashlib
import operator

import numpy as np

SHAPES = ((288, 64), (64,), (64, 32), (32,), (32, 4), (4,))
PARAMETERS = 20_708
GENOME_BYTES = PARAMETERS * 4
DTYPE = np.dtype("<f4")


def active_features(board):
    """Return the 16 active indices of the 288-dimensional one-hot encoding."""
    if len(board) != 16:
        raise ValueError("Expected 16 row-major tile values")
    indices = []
    for cell, value in enumerate(board):
        tile = operator.index(value)
        if tile != 0 and (tile < 2 or tile & (tile - 1)):
            raise ValueError(f"Invalid tile at cell {cell}: {tile}")
        rank = max(0, tile.bit_length() - 1)
        indices.append(cell * 18 + min(17, rank))
    return indices


def encode_board(board):
    observation = np.zeros(288, dtype=DTYPE)
    observation[active_features(board)] = 1
    return observation


class Policy:
    def __init__(self, genome):
        self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = unpack(genome)

    def logits(self, board):
        first = np.tanh(self.w1[active_features(board)].sum(axis=0) + self.b1)
        return self._output(first)

    def reference_logits(self, board):
        first = np.tanh(encode_board(board) @ self.w1 + self.b1)
        return self._output(first)

    def _output(self, first):
        second = np.tanh(first @ self.w2 + self.b2)
        return second @ self.w3 + self.b3

    def choose(self, board, legal):
        return select_action(self.logits(board), legal) if any(legal) else None


def select_action(logits, legal):
    if len(logits) != 4 or len(legal) != 4 or not np.isfinite(logits).all():
        raise ValueError("Invalid action logits or legal mask")
    # max retains the first tied action: UP, RIGHT, DOWN, LEFT.
    return max((i for i in range(4) if legal[i]), key=logits.__getitem__, default=None)


def unpack(genome):
    if not isinstance(genome, bytes) or len(genome) != GENOME_BYTES:
        raise ValueError("Invalid immutable FP32 genome size")
    flat = np.frombuffer(genome, dtype=DTYPE)
    if not np.isfinite(flat).all():
        raise ValueError("Non-finite genome")
    parts = []
    offset = 0
    for shape in SHAPES:
        count = int(np.prod(shape))
        parts.append(flat[offset : offset + count].reshape(shape))
        offset += count
    return parts


def genome_hash(genome):
    return hashlib.sha256(genome).hexdigest()


def initialize(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    parts = []
    for fan_in, fan_out in SHAPES[::2]:
        limit = np.sqrt(6 / (fan_in + fan_out))
        parts.append(rng.uniform(-limit, limit, (fan_in, fan_out)).astype(DTYPE).tobytes())
        parts.append(bytes(fan_out * 4))
    return b"".join(parts)


def mutate(genome, seed, rate=0.05, scale=0.1):
    rng = np.random.Generator(np.random.PCG64(seed))
    children = []
    changed = 0
    parts = unpack(genome)
    for weights, biases in zip(parts[::2], parts[1::2], strict=True):
        sigma = scale * np.sqrt(2 / sum(weights.shape))
        for array in (weights, biases):
            child = array.copy()
            mask = rng.random(child.shape) < rate
            child[mask] += rng.normal(0, sigma, int(mask.sum())).astype(DTYPE)
            changed += int(np.count_nonzero(child != array))
            children.append(child.astype(DTYPE, copy=False).tobytes())
    result = b"".join(children)
    unpack(result)
    return result, changed
