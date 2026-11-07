"""Action availability from mechanics only; no directional preferences or strategy."""

import numpy as np

from learning_2048.rules import move
from learning_2048.training.observation import decode_board, encode_board


def legal_actions(board) -> np.ndarray:
    encode_board(board)  # Validate before using the pure mechanics.
    values = tuple(int(v) for v in board)
    return np.array([move(values, action)[2] for action in range(4)], dtype=bool)


def observation_mask(observation) -> np.ndarray:
    return legal_actions(decode_board(observation))
