"""Read-only paired diagnostic checks on static synthetic boards."""

import numpy as np

from learning_2048_phase14.kernel import choose
from learning_2048_phase610.expectimax_fast import action_values2
from scripts.analyze_phase617 import compare_arrival, visit, weight_summary


def test_equal_weights_produce_no_same_board_action_change():
    weights = np.zeros((17, 16**4), np.float32)
    board = np.array([12, 1, 2, 0]+[0]*12, np.int8)
    q, legal, _ = action_values2(weights, board, 0, True)
    action = int(choose(q, legal, 0.25))
    chance = np.zeros((3, 2), np.float64)
    ties = np.array([0.25], np.float64)
    out = visit(weights, weights, board, np.array([action], np.int8), chance, ties, 0, 0)
    assert out[0][0] == 1 and out[0][1] == 0 and out[0][9] == 0 and out[0][10] == 0
    assert not np.count_nonzero(weights)


def test_arrival_comparison_and_terminal_handling():
    weights = np.zeros((17, 16**4), np.float32)
    board = np.array([12, 1, 2, 0]+[0]*12, np.int8)
    result = compare_arrival(weights, weights, board, 0.3)
    assert result["a"] == result["b"] and result["q1"] == result["q2"]
    assert result["q1_regret"] == 0
    terminal = np.array([1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1], np.int8)
    assert compare_arrival(weights, weights, terminal, 0.3) is None


def test_weight_digit_grouping():
    a = np.zeros((17, 16**4), np.float32)
    b = a.copy()
    b[0, 12] = 5
    b[1, 13] = -2
    result = weight_summary(a, b)
    assert result["4096_max"]["changed"] == 1
    assert result["8192_max"]["changed"] == 1
    assert result["16384_max"]["changed"] == 0
