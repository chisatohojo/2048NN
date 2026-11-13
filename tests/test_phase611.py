from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase14.kernel import choose
from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase64.expectimax import action_values_depth, play
from learning_2048_phase610.expectimax_fast import (
    action_values2,
    action_values3_budgeted,
    play2,
    selective_values,
)


@pytest.fixture(scope="module")
def weights():
    path = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not path.exists():
        pytest.skip("saved model unavailable")
    return load_checkpoint(path)[0]


@pytest.mark.parametrize("goal", [0, 11, 12, 13])
def test_fast_values_and_actions(weights, goal):
    boards = [
        np.array([13, 0, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6], np.int8),
        np.array([13, 14, 13, 14, 14, 13, 14, 13, 13, 14, 13, 14, 14, 13, 14, 13], np.int8),
        np.zeros(16, np.int8),
    ]
    for b in boards:
        for paid in (False, True):
            old = action_values_depth(weights, b, goal, paid, 2)
            new = action_values2(weights, b, goal, paid)
            assert np.array_equal(old[1], new[1]) and old[2] == new[2]
            assert np.allclose(old[0][old[1]], new[0][new[1]], rtol=1e-12, atol=1e-10)
            if old[1].any():
                for tie in (0.0, 0.25, 0.5, 0.999):
                    assert choose(old[0], old[1], tie) == choose(new[0], new[1], tie)


def test_fast_full_game_same_as_reference(weights):
    seed = 119000000000000
    chance = np.random.default_rng(seed).random((4002, 2))
    ties = np.random.default_rng(seed + 2**40).random(4000)
    old, new = play(weights, chance, ties, 0, 2), play2(weights, chance, ties, 0)
    assert old[0] == new[0] and old[1] == new[1] and old[2] == new[2]
    assert old[3:6] == new[3:6] and old[9] == new[6]
    assert np.array_equal(old[10], new[7])


def test_three_ply_exact_or_whole_two_ply_fallback(weights):
    board = np.array([1, 0, 2, 3, 1, 0, 0, 2, 0, 1, 2, 3, 4, 1, 0, 2], np.int8)
    before = board.copy()
    old = action_values_depth(weights, board, 0, False, 3)
    q3, nodes, complete = action_values3_budgeted(weights, board, 0, False, 0, 1000000)
    assert (
        complete
        and nodes == old[2]
        and np.allclose(q3[old[1]], old[0][old[1]], rtol=1e-12, atol=1e-10)
    )
    q2, mask, count = action_values2(weights, board, 0, False)
    result = selective_values(weights, board, 0, False, 1e9, 129)
    assert result[3] and result[4] and result[2] <= 129
    assert np.array_equal(result[0], q2) and np.array_equal(result[1], mask)
    assert np.array_equal(board, before)
    full = selective_values(weights, board, 0, False, 1e9, 1000000)
    assert full[3] and not full[4] and full[2] == count + old[2]
    assert np.allclose(full[0][mask], old[0][mask], rtol=1e-12, atol=1e-10)
    exact_limit = selective_values(weights, board, 0, False, 1e9, count + old[2])
    assert exact_limit[4] and np.array_equal(exact_limit[0], q2)
    with pytest.raises(ValueError):
        selective_values(weights, board, 0, False, 1e9, 128)


@pytest.mark.parametrize("goal,paid", [(0, False), (11, False), (12, True), (13, True)])
def test_three_ply_matches_goal_bonus_and_terminal_rules(weights, goal, paid):
    board = np.array([10, 10, 0, 2, 11, 0, 4, 5, 9, 6, 7, 8, 13, 8, 9, 10], np.int8)
    old = action_values_depth(weights, board, goal, paid, 3)
    result, count, complete = action_values3_budgeted(weights, board, goal, paid, 0, 1000000)
    assert complete and count == old[2]
    assert np.allclose(result[old[1]], old[0][old[1]], rtol=1e-12, atol=1e-10)
