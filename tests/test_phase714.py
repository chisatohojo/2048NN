"""Exact two-move backups and frozen continuation invariants."""

import numpy as np
import pytest
import torch

from learning_2048.afterstate.search import SCALE, action_values
from learning_2048.afterstate.training import ValueNetwork
from learning_2048.afterstate.value import BYTES, initialize
from scripts.phase714_stages import exact_reference
from scripts.phase714_td import backup, expand, targets

HAND = [1, 1] + [0] * 14
END = [1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3]


def test_exact_target_includes_root_once_and_terminal_zero():
    network = ValueNetwork(bytes(BYTES)).requires_grad_(False)
    boards = np.array([HAND, END], np.int8)
    q, _, _ = backup(network.arrays(), boards)
    expected = (4 + 8 * 0.1 * 6 / 15) / SCALE
    assert q[0, 3] == pytest.approx(expected)
    result, _, _ = targets(network, boards)
    assert result[1].item() == 0 and not result.requires_grad


def test_batch_matches_reference_on_high_and_near_terminal_boards():
    network = ValueNetwork(initialize(897)).requires_grad_(False)
    almost = END.copy()
    almost[0] = 0
    high = [11, 10, 9, 0, 1, 2, 1, 2, 3, 4, 3, 4, 2, 3, 2, 1]
    boards = np.array([almost, high], np.int8)
    q, branches, leaves = backup(network.arrays(), boards)
    for index, board in enumerate(boards):
        same = action_values(board, network.arrays(), 2)[0]
        np.testing.assert_allclose(q[index], same, rtol=2e-6, atol=2e-5)
        np.testing.assert_allclose(q[index], exact_reference(board, network), rtol=2e-6, atol=2e-5)
    _, leaf_boards, _, bounds, parents, probability = expand(boards)
    assert branches == len(parents) and leaves == len(leaf_boards)
    assert np.any(np.diff(bounds) == 0)
    totals = np.bincount(parents, weights=probability, minlength=8).reshape(2, 4)
    np.testing.assert_allclose(totals, np.isfinite(q), atol=1e-12, rtol=0)


def test_nonfinite_leaf_fails_before_learning():
    network = ValueNetwork(initialize(21))
    with torch.no_grad():
        network.layers[-1].fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        targets(network, np.array([HAND], np.int8))
