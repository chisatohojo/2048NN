import copy

import numpy as np
import pytest

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose
from learning_2048_phase610.expectimax_fast import action_values2, max_one_no_indices
from scripts.experiment_phase614 import new_game
from scripts.phase613_core import streams
from scripts.phase621_policy import adjusted_values2, decision, leaf_value, max_one, values
from scripts.phase621_reference import reference_values
from scripts.phase621_runner import branch_segment, new_branch


@pytest.fixture
def weights():
    return np.zeros((17, 16**4), np.float32)


@pytest.mark.parametrize("empty", [0, 1, 2, 3, 4, 8, 15])
def test_exact_leaf_correction_and_cap(weights, empty):
    b = np.array([12] + [1] * (15 - empty) + [0] * empty, np.int8)
    # Full all-equal neighbors are mergeable; a terminal case is tested separately.
    assert leaf_value(weights, b, True) == 100 * min(empty, 4)
    assert leaf_value(weights, b, False) == 0


def test_independent_terminal_has_no_bonus_or_weight_value(weights):
    weights[:] = 33
    terminal = np.array([12, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2], np.int8)
    assert not candidates(terminal)[2].any()
    assert leaf_value(weights, terminal, True) == 0
    assert max_one(weights, terminal, 0, True, True) == 0
    assert max_one_no_indices(weights, terminal, 0, True) == 0
    q, mask, _ = values(weights, terminal, True, True)
    assert not mask.any() and np.isneginf(q).all()


def test_virtual_4096_does_not_enable_correction(weights):
    b = np.array([11, 11] + [0] * 14, np.int8)
    assert any(row.max() == 12 for row in candidates(b)[0])
    actual = values(weights, b, True, True)
    original = action_values2(weights, b, 0, True)
    for a, z in zip(actual, original, strict=True):
        assert np.array_equal(a, z)


def test_fixed_reference_and_reward_paid_flag(weights):
    b = np.array([12, 10, 10, 1, 2, 2, 1, 0] + [0] * 8, np.int8)
    for paid in (False, True):
        q, mask, nodes = values(weights, b, paid, True)
        ref, legal, n = reference_values(weights, b, paid, True)
        assert np.array_equal(mask, legal) and nodes == n
        assert np.allclose(q[mask], ref[mask], rtol=0, atol=1e-9)
    q_unpaid, legal, _ = values(weights, b, False, True)
    q_paid, _, _ = values(weights, b, True, True)
    assert np.allclose(q_unpaid[legal] - q_paid[legal], 4096, rtol=0, atol=1e-9)


def test_disabled_clone_exact_and_root_q_change_not_accumulated(weights):
    b = np.array([12, 2, 2, 0, 1, 0, 0, 0] + [0] * 8, np.int8)
    old, legal, nodes = action_values2(weights, b, 0, True)
    off, mask, n = adjusted_values2(weights, b, 0, True, False)
    assert np.array_equal(old, off) and np.array_equal(legal, mask) and nodes == n
    on, mask, _ = values(weights, b, True, True)
    assert np.all(on[mask] - old[mask] <= 400 + 1e-9)
    assert np.all(on[mask] - old[mask] >= -1e-9)


def test_ties_mask_and_game_rng_are_unchanged(weights):
    b = np.array([12] + [0] * 15, np.int8)
    rng = np.random.default_rng(320000000000050)
    before = copy.deepcopy(rng.bit_generator.state)
    for uniform in (0.0, 0.25, 0.5, 0.999):
        action, q, mask, _ = decision(weights, b, True, uniform, True)
        assert action == choose(q, mask, uniform)
        assert np.array_equal(mask, candidates(b)[2])
    assert rng.bit_generator.state == before


def test_checkpoint_roundtrip_preserves_actions_board_and_true_score(weights):
    import json

    p = new_game(np.array([12, 2, 2] + [0] * 13, np.int8), 500, True)
    prefix = {**p, "actions": [0] * 3}
    start = new_branch(prefix)
    start["seed"] = 320000000000060
    chance, ties = streams(start["seed"])
    uninterrupted = branch_segment(start, weights, chance, ties, True, limit=12)
    partial = branch_segment(start, weights, chance, ties, True, limit=5)
    restored = json.loads(json.dumps(partial))
    resumed = branch_segment(restored, weights, chance, ties, True, limit=7)
    for key in ("actions", "board", "score", "scores", "ranks", "legal", "corner", "end_rng"):
        assert uninterrupted[key] == resumed[key]
    board = np.array(start["board"], np.int8)
    score = start["score"]
    from learning_2048_phase14.kernel import spawn

    for i, a in enumerate(uninterrupted["actions"]):
        after, gains, _ = candidates(board)
        score += int(gains[a])
        board = spawn(after[a], *chance[start["start"] + i + 2])
    assert score == uninterrupted["score"]


def test_runner_carries_inflight_state_and_skips_completed_ids(tmp_path, monkeypatch, weights):
    from scripts import phase621_runner as runner

    monkeypatch.setattr(runner, "check_budget", lambda: 0.0)
    monkeypatch.setattr(runner, "verify_inputs", lambda _: None)
    monkeypatch.setattr(runner, "load_checkpoint", lambda _: (weights.copy(), {}))

    def fake_segment(game, *_):
        result = copy.deepcopy(game)
        result["actions"].append(0)
        result["over"] = len(result["actions"]) == 3
        return result

    monkeypatch.setattr(runner, "run_segment", fake_segment)
    plan = {
        "models": [{"path": "stub", "sha256": "stub"} for _ in range(5)],
        "seed_start": 320100000001000,
        "seed_count": 1,
    }
    root = tmp_path / "state-machine"
    assert not runner.run(plan, root, max_commits=2)["complete"]
    assert runner.run(plan, root)["complete"]
    records = list(runner.iter_chains(root / "records"))
    complete = [r for _, r in records if r["complete"]]
    assert len(records) == 15 and len(complete) == 5
    assert all(len(r["prefix"]["actions"]) == 3 for r in complete)
    assert runner.run(plan, root)["commits_this_invocation"] == 0
