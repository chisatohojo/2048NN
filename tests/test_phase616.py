"""Stage selection, copy isolation and boundary regression tests."""

import hashlib

import numpy as np
import pytest

from learning_2048_phase6.kernel import candidates
from learning_2048_phase61.kernel import action_values
from learning_2048_phase61.two_stage import SHAPE, TwoStagePolicy
from learning_2048_phase610.expectimax_fast import action_values2


@pytest.fixture
def weights():
    return np.zeros(SHAPE, np.float32)


def test_copies_are_independent_and_original_is_frozen(weights):
    original = hashlib.sha256(weights.tobytes()).hexdigest()
    policy = TwoStagePolicy(weights)
    assert policy.stage1_sha256 == original
    assert not policy.stage1.flags.writeable
    policy.stage2[0, 0] = 3
    assert weights[0, 0] == 0 and policy.stage1[0, 0] == 0
    with pytest.raises(ValueError):
        policy.stage1[0, 0] = 1
    with pytest.raises(ValueError):
        policy.stage1.flags.writeable = True
    with pytest.raises(AttributeError):
        policy.stage1 = weights


def test_hypothetical_4096_does_not_switch_stage(weights):
    policy = TwoStagePolicy(weights, np.ones(SHAPE, np.float32))
    board = np.array([11, 11, 0, 0] + [0]*12, np.int8)
    q, legal, nodes, stage = policy.evaluate(board, paid2048=True)
    expected, expected_legal, expected_nodes = action_values2(weights, board, 0, True)
    assert stage == 1 and nodes == expected_nodes
    np.testing.assert_array_equal(q, expected)
    np.testing.assert_array_equal(legal, expected_legal)


def test_real_4096_switches_only_after_observation(weights):
    policy = TwoStagePolicy(weights, np.ones(SHAPE, np.float32))
    board = np.array([12, 1, 2, 0] + [0]*12, np.int8)
    q, legal, nodes, stage = policy.evaluate(board, paid2048=True)
    expected, expected_legal, expected_nodes = action_values2(policy.stage2, board, 0, True)
    assert stage == 2 and nodes == expected_nodes
    np.testing.assert_array_equal(q, expected)
    np.testing.assert_array_equal(legal, expected_legal)


@pytest.mark.parametrize("board", [[0]*15, [0]*15+[-1], [0]*15+[16], [0.5]*16])
def test_invalid_boards_rejected(weights, board):
    with pytest.raises(ValueError):
        TwoStagePolicy(weights).evaluate(board, paid2048=False)


def test_invalid_tie_value_rejected(weights):
    with pytest.raises(ValueError):
        TwoStagePolicy(weights).choose([0]*16, paid2048=False, uniform=1)


def test_one_step_bootstrap_can_disagree_with_two_ply_behavior():
    board = np.array([12, 2, 5, 3, 1, 3, 0, 2, 3, 0, 0, 0, 0, 1, 0, 0], np.int8)
    weights = np.random.default_rng(3).normal(0, 1000, SHAPE).astype(np.float32)
    boards, gains, legal = candidates(board)
    one = action_values(weights, board, boards, gains, legal, 0, True, True, 0)
    two, _, _ = action_values2(weights, board, 0, True)
    assert np.argmax(one) != np.argmax(two)
    assert one[np.argmax(two)] < np.max(one)
