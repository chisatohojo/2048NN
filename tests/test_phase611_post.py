from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase610.expectimax_fast import play_selective, selective_values


def test_selective_search_does_not_mutate_inputs():
    path = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not path.exists():
        pytest.skip("saved model unavailable")
    weights, _ = load_checkpoint(path)
    before_weights = weights.copy()
    board = np.array([10, 10, 0, 2, 11, 0, 4, 5, 9, 6, 7, 8, 13, 8, 9, 10], np.int8)
    before_board = board.copy()
    selective_values(weights, board, 0, False, 1000000.0, 10000)
    rng = np.random.default_rng(126000000000000)
    chance = rng.random((32, 2))
    ties = rng.random(30)
    before_chance, before_ties = chance.copy(), ties.copy()
    play_selective(weights, chance, ties, 0, 10.893623104348627, 10000)
    assert np.array_equal(weights, before_weights)
    assert np.array_equal(board, before_board)
    assert np.array_equal(chance, before_chance) and np.array_equal(ties, before_ties)
