"""Two-stage inference: choose weights only from the actual observed board."""

import hashlib

import numpy as np

from learning_2048_phase14.kernel import choose
from learning_2048_phase610.expectimax_fast import action_values2

SHAPE = (17, 16**4)


def _copy_weights(weights):
    if (not isinstance(weights, np.ndarray) or weights.shape != SHAPE
            or weights.dtype != np.float32 or not np.isfinite(weights).all()
            or np.max(np.abs(weights)) > 1e7):
        raise ValueError("Expected finite bounded V2 weights")
    return np.ascontiguousarray(weights).copy()


class TwoStagePolicy:
    """Keep the original weights frozen; copy Stage 2 or load a separate copy."""

    def __init__(self, stage1, stage2=None):
        source = _copy_weights(stage1)
        self._stage1 = np.frombuffer(source.tobytes(), dtype=np.float32).reshape(SHAPE)
        self.stage2 = _copy_weights(stage1 if stage2 is None else stage2)
        self.stage1_sha256 = hashlib.sha256(self.stage1.tobytes()).hexdigest()

    @property
    def stage1(self):
        return self._stage1

    def evaluate(self, board, *, paid2048, goal=0):
        """Return frozen two-ply values; virtual future states cannot switch stage."""
        board = np.asarray(board)
        if (board.shape != (16,) or board.dtype.kind not in "iu"
                or np.any(board < 0) or np.any(board > 15)):
            raise ValueError("Expected 16 tile ranks between 0 and 15")
        if type(paid2048) is not bool or type(goal) is not int or not 0 <= goal <= 15:
            raise ValueError("Invalid history flag or goal rank")
        ranks = board.astype(np.int8)
        stage = 2 if np.max(ranks) >= 12 else 1
        weights = self.stage2 if stage == 2 else self.stage1
        q, legal, nodes = action_values2(weights, ranks, goal, paid2048)
        return q, legal, nodes, stage

    def choose(self, board, *, paid2048, uniform, goal=0):
        if not np.isfinite(uniform) or not 0 <= uniform < 1:
            raise ValueError("Tie-break uniform must be in [0, 1)")
        q, legal, nodes, stage = self.evaluate(board, paid2048=paid2048, goal=goal)
        if not np.any(legal):
            raise ValueError("Game has no legal action")
        return int(choose(q, legal, uniform)), q, legal, nodes, stage
