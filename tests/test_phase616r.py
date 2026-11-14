"""Independent checks of two-ply on-policy afterstate TD updates."""

import numpy as np
import pytest

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from learning_2048_phase14.mechanics import PATTERNS
from learning_2048_phase61.kernel import action_values, addresses, value
from learning_2048_phase61.onpolicy import apply_td, learn_segment, selected_target
from learning_2048_phase61.two_stage import SHAPE, TwoStagePolicy
from learning_2048_phase610.expectimax_fast import action_values2
from scripts import train_phase616r as trainer
from scripts.analyze_phase616r import summarize


def test_disagreeing_policies_use_selected_one_ply_return():
    board = np.array([12, 2, 5, 3, 1, 3, 0, 2, 3, 0, 0, 0, 0, 1, 0, 0], np.int8)
    weights = np.random.default_rng(3).normal(0, 1000, SHAPE).astype(np.float32)
    boards, gains, legal = candidates(board)
    q1 = action_values(weights, board, boards, gains, legal, 0, True, True, 0)
    q2, _, _ = action_values2(weights, board, 0, True)
    action, greedy, target, old_target = selected_target(weights, board, True, 0.5)
    assert action == int(np.argmax(q2)) != greedy == int(np.argmax(q1))
    assert target == q1[action] and old_target == q1[greedy] and target != old_target
    assert target != q2[action]


def test_terminal_and_single_legal_action():
    weights = np.zeros(SHAPE, np.float32)
    terminal = np.array([1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1], np.int8)
    assert selected_target(weights, terminal, True, 0.3) == (-1, -1, 0.0, 0.0)
    board = np.array([1, 2, 3, 4]+[0]*12, np.int8)
    _, _, legal = candidates(board)
    assert legal.sum() == 1
    selected, greedy, target, old = selected_target(weights, board, False, 0.7)
    assert selected == greedy == int(np.flatnonzero(legal)[0])
    assert target == old


def test_terminal_update_has_zero_bootstrap():
    weights = np.ones(SHAPE, np.float32)
    board = np.array([5, 3, 5, 2, 3, 2, 3, 1, 5, 3, 1, 5, 2, 5, 5, 4], np.int8)
    chance = np.array([[0.1, 0.0]], np.float64)
    ties = np.zeros(2, np.float64)
    out = learn_segment(weights, board, True, -1, chance, ties, 0, 1, 0.1)
    assert out[-1] and out[2] == -1
    assert out[4][0] == -17.0


def test_nonterminal_boundary_carries_selected_action():
    weights = np.zeros(SHAPE, np.float32)
    board = np.array([12, 1, 2, 0]+[0]*12, np.int8)
    chance = np.array([[0.1, 0.0]], np.float64)
    ties = np.array([0.25, 0.75], np.float64)
    out = learn_segment(weights, board, True, -1, chance, ties, 0, 1, 0.1)
    assert not out[-1] and out[2] >= 0


def test_reward_history_and_no_4096_bonus():
    weights = np.zeros(SHAPE, np.float32)
    board = np.array([10, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5], np.int8)
    action, _, target_unpaid, _ = selected_target(weights, board, False, 0.0)
    selected, _, target_paid, _ = selected_target(weights, board, True, 0.0)
    assert action == selected and target_unpaid-target_paid == 4096
    board[:2] = 11
    _, _, target, _ = selected_target(weights, board, True, 0.0)
    assert target == 4096


def test_two_ply_ties_use_given_uniform():
    weights = np.zeros(SHAPE, np.float32)
    board = np.array([1]+[0]*15, np.int8)
    a, g, t, old = selected_target(weights, board, False, 0.0)
    b, h, u, old2 = selected_target(weights, board, False, 0.999)
    assert a != b and g != h and t == u == old == old2


def test_update_matches_independent_tuple_reference_and_keeps_stage1():
    policy = TwoStagePolicy(np.zeros(SHAPE, np.float32))
    board = np.array([12, 1, 2, 0]+[0]*12, np.int8)
    expected = policy.stage2.copy()
    delta, indices = apply_td(policy.stage2, board, 17.0, 0.1)
    assert delta == 17.0
    for p in range(len(PATTERNS)):
        expected[p, indices[p]] += np.float32(0.1)
    np.testing.assert_allclose(policy.stage2, expected, atol=1e-7, rtol=0)
    assert np.count_nonzero(policy.stage1) == 0
    np.testing.assert_array_equal(indices, addresses(board))
    assert value(policy.stage2, board) > 0


def test_cached_action_and_checkpoint_resume(tmp_path):
    initial_weights = np.random.default_rng(77).normal(0, 1, SHAPE).astype(np.float32)
    board = np.array([12, 1, 2, 0]+[0]*12, np.int8)
    rng = np.random.default_rng(171000000000000)
    chance, ties = rng.random((102, 2)), rng.random(103)
    whole_weights = initial_weights.copy()
    whole = learn_segment(whole_weights, board, True, -1, chance, ties, 0, 60, 0.1)
    split_weights = initial_weights.copy()
    first = learn_segment(split_weights, board, True, -1, chance, ties, 0, 25, 0.1)
    assert not first[-1]
    path = tmp_path / "checkpoint.npz"
    np.savez(path, weights=split_weights, board=first[0], paid=first[1], pending=first[2])
    with np.load(path, allow_pickle=False) as saved:
        restored_weights = saved["weights"].copy()
        restored_board = saved["board"].copy()
        restored_paid = bool(saved["paid"])
        pending = int(saved["pending"])
    second = learn_segment(restored_weights, restored_board, restored_paid, pending,
                           chance, ties, 25, 35, 0.1)
    assert second[3][0] == pending
    np.testing.assert_array_equal(np.concatenate((first[3], second[3])), whole[3])
    np.testing.assert_array_equal(restored_weights, whole_weights)
    np.testing.assert_array_equal(second[0], whole[0])
    np.testing.assert_array_equal(np.concatenate((first[4], second[4])), whole[4])
    np.testing.assert_array_equal(first[5]+second[5], whole[5])


def test_next_action_selected_before_update_is_executed():
    weights = np.random.default_rng(44).normal(0, 10, SHAPE).astype(np.float32)
    board = np.array([12, 1, 2, 0]+[0]*12, np.int8)
    chance = np.array([[0.1, 0.2], [0.5, 0.8]], np.float64)
    ties = np.array([0.2, 0.7, 0.4], np.float64)
    first = selected_target(weights, board, True, ties[0])[0]
    boards, _, _ = candidates(board)
    actual_next = spawn(boards[first], *chance[0])
    expected_next = selected_target(weights, actual_next, True, ties[1])[0]
    out = learn_segment(weights, board, True, -1, chance, ties, 0, 2, 0.1)
    assert out[3].tolist() == [first, expected_next]


def test_inflight_batch_blocks_resume_without_touching_marker(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    folder = root / "train"
    folder.mkdir(parents=True)
    marker = folder / "batch-inflight.json"
    marker.write_text('{"batch_index": 0}', encoding="utf-8")
    monkeypatch.setattr(trainer, "ROOT", root)
    with pytest.raises(RuntimeError, match="Unresolved"):
        trainer.train({}, 0, 0)
    assert marker.read_text() == '{"batch_index": 0}'


def test_paired_analysis_direction_and_denominator():
    rows = []
    for j in range(2):
        for i in range(5):
            def branch(win):
                return {"win8192": win, "win16384": False, "over": True, "moves": 1,
                        "score": 0, "nodes": 1, "seconds": 0.1}
            rows.append({"id": f"{j}/{i}", "prefix": {"reached": True,
                         "reached2048": True},
                         "branches": {"A": branch(False), "B": branch(j == 0)}})
    out = summarize(rows)
    assert out["B_minus_A"]["pooled"] == 0.5
    assert out["B_minus_A"]["b_only"] == 5
