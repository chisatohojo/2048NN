"""Phase 7.15 invariants for exact expansion and deduplication."""

import numpy as np
import torch

from learning_2048.afterstate.training import ValueNetwork
from learning_2048.afterstate.value import initialize
from learning_2048_phase6.kernel import candidates
from scripts.phase714_td import expand
from scripts.phase714_td import targets as previous_targets
from scripts.phase715_td import fill_choices, fused_expand, table, targets, unique_inputs


def test_exact_encoded_dedup_only_reuses_same_ordered_inputs():
    boards = np.zeros((5, 16), np.int8)
    boards[1, 1] = boards[2, 1] = 17
    boards[2, 1] = 21
    boards[3, 2] = 17
    unique, indices = unique_inputs(boards)
    assert len(unique) == 3
    assert indices.tolist() == [0, 1, 1, 2, 0]
    np.testing.assert_array_equal(np.minimum(unique[indices], 17), np.minimum(boards, 17))


def test_lookup_uses_frozen_rules_including_large_rank_fallback():
    rng = np.random.default_rng(121)
    boards = [*rng.integers(0, 16, (100, 16), dtype=np.int8)]
    boards += [np.array([15, 15] + [0] * 14, np.int8), np.array([16, 16] + [0] * 14, np.int8)]
    actual = (np.empty((4, 16), np.int8), np.empty(4, np.int64), np.empty(4, np.bool_))
    lookup = table()
    for board in boards:
        fill_choices(board, *actual, *lookup)
        for values, expected in zip(actual, candidates(board), strict=True):
            np.testing.assert_array_equal(values, expected)
    field = np.array([[1, 1] + [0] * 14, [15, 15] + [0] * 14], np.int8)
    for actual_part, baseline in zip(fused_expand(field, *lookup), expand(field), strict=True):
        np.testing.assert_array_equal(actual_part, baseline)


def test_dedup_preserves_branch_cost_and_frozen_target():
    net = ValueNetwork(initialize(18)).requires_grad_(False)
    board = [1, 1] + [0] * 14
    states = np.array([board, board, [2, 2] + [0] * 14], np.int8)
    a, b, n = previous_targets(net, states)
    actual, branches, requests = targets(net, states)
    torch.testing.assert_close(actual, a, atol=2e-5, rtol=2e-6)
    assert (branches, requests) == (b, n)
    assert not actual.requires_grad
