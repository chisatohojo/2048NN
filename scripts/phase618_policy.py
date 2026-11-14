"""Frozen value interpolation for the existing two-ply search."""

import numpy as np

from learning_2048_phase14.kernel import choose
from learning_2048_phase610.expectimax_fast import action_values2

ALPHAS = (0.0, 0.10, 0.25, 1.0)


def mixed_weights(one, two, alpha):
    if alpha not in ALPHAS or one.shape != (17, 16**4) or two.shape != one.shape:
        raise ValueError("Invalid weights or unregistered blend")
    if one.dtype != np.float32 or two.dtype != np.float32:
        raise ValueError("Expected saved float32 V2 tables")
    if not np.isfinite(one).all() or not np.isfinite(two).all():
        raise ValueError("Nonfinite weights")
    if alpha == 0:
        result = one.copy()
    elif alpha == 1:
        result = two.copy()
    else:
        # Float64 avoids rounding each blended table entry to float32.
        result = (1-alpha)*one.astype(np.float64) + alpha*two.astype(np.float64)
    return np.frombuffer(result.tobytes(), dtype=result.dtype).reshape(result.shape)


def evaluate(one, mixed, board, paid, uniform):
    """Select once from the real board; never switch on virtual search nodes."""
    board = np.asarray(board, dtype=np.int8)
    if board.shape != (16,) or np.any(board < 0) or np.any(board > 15):
        raise ValueError("Invalid board")
    if not 0 <= uniform < 1:
        raise ValueError("Invalid tie uniform")
    weights = mixed if np.max(board) >= 12 else one
    q, legal, nodes = action_values2(weights, board, 0, paid)
    action = int(choose(q, legal, uniform)) if np.any(legal) else -1
    return action, q, legal, nodes
