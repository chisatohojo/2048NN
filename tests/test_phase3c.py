import json
from dataclasses import asdict

import numpy as np
import pytest

from learning_2048_phase3b.statistics import t95_critical
from learning_2048_phase3c.kernel import trace_update
from learning_2048_phase3c.model import Config, TraceTuple
from learning_2048_phase3c.protocol import validate
from learning_2048_phase3c.statistics import contrast, critical, verdict
from learning_2048_phase13.protocol import t4_quantile
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import PATTERNS, line_tables
from learning_2048_phase14.model import Config as OldConfig
from learning_2048_phase14.model import NTuple


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.8])
@pytest.mark.parametrize("horizon", [3, 32])
def test_trace_updates_match_dense_reference_with_repeated_features(lam, horizon):
    weights = np.zeros((17, 4), np.float32)
    reference = weights.astype(float)
    history = np.empty((horizon, 17), np.int64)
    features = []
    for t in range(40):
        addresses = np.array([(t // 2 + p) % 4 for p in range(17)])
        features.append(addresses)
        history[t % horizon] = addresses
        target = 1.0 + t % 3
        delta = target - sum(reference[p, addresses[p]] for p in range(17))
        trace = np.zeros_like(reference)
        for age in range(min(t + 1, horizon)):
            for p in range(17):
                trace[p, features[t - age][p]] += lam**age
        reference += 0.1 / 17 * delta * trace
        actual_delta, writes = trace_update(
            weights, history, t, target, 0.1, np.array([lam**i for i in range(horizon)])
        )
        assert actual_delta == pytest.approx(delta, abs=2e-6)
        assert writes == min(t + 1, horizon) * 17
        np.testing.assert_allclose(weights, reference, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("max_steps", [1, 37, 2000])
def test_lambda_zero_matches_original_weights_actions_and_all_episode_fields(max_steps):
    config = Config(max_steps=max_steps, lam=0.0)
    model = TraceTuple(config)
    base = asdict(config)
    del base["lam"], base["horizon"]
    original = NTuple(OldConfig(**base))
    for _ in range(12):
        seed = config.seed + model.games
        actual = model.episode(seed, learning=True)
        assert actual.pop("feature_writes") == actual["length"] * 17
        assert actual == original.episode(seed, learning=True)
        np.testing.assert_array_equal(model.weights, original.weights)
    assert model.steps == original.steps and model.updates == original.updates


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.8])
def test_save_resume_is_bit_exact_and_traces_do_not_cross_episodes(tmp_path, lam):
    model = TraceTuple(Config(lam=lam))
    for _ in range(5):
        model.episode(model.config.seed + model.games, learning=True)
    path = tmp_path / "model.npz"
    model.save(path)
    restored = TraceTuple.load(path)
    for _ in range(4):
        seed = model.config.seed + model.games
        assert model.episode(seed, learning=True) == restored.episode(seed, learning=True)
        np.testing.assert_array_equal(model.weights, restored.weights)
        assert model.feature_writes == restored.feature_writes
    before = model.weights.copy(), model.games, model.steps
    assert model.episode(81001) == restored.episode(81001)
    np.testing.assert_array_equal(model.weights, before[0])
    assert (model.games, model.steps) == before[1:]
    with pytest.raises(FileExistsError):
        model.save(path)


def test_trace_terminal_zero_bootstrap_and_external_limit_bootstrap():
    assert old.td_target(np.array([99.0, -np.inf]), True, False) == 0
    assert old.td_target(np.array([99.0, -np.inf]), False, True) == 99
    # Terminal delta must update past features as well as the current feature.
    weights = np.ones((17, 3), np.float32)
    history = np.tile(np.array([0, 1])[:, None], (1, 17))
    delta, _ = trace_update(weights, history, 1, 0.0, 0.1, np.array([1.0, 0.8]))
    assert delta == -17
    np.testing.assert_allclose(weights[:, 0], 0.92)
    np.testing.assert_allclose(weights[:, 1], 0.90)
    np.testing.assert_array_equal(weights[:, 2], 1)


def test_afterstate_target_includes_next_merge_reward_not_previous_reward():
    weights = np.zeros((17, 12**4), np.float32)
    board = np.array([1, 1, 2, 0] + [0] * 12, np.int8)
    boards, gains, legal = old.candidates(board, *line_tables())
    q = old.action_values(weights, boards, gains, legal)
    assert q.max() == 4
    assert old.td_target(q, False) == 4


def test_shared_cell_patterns_are_separate_tables_and_symmetry_is_rejected():
    assert len(PATTERNS) == 17
    weights = np.zeros((17, 4), np.float32)
    history = np.zeros((1, 17), np.int64)
    trace_update(weights, history, 0, 17.0, 0.1, np.ones(1))
    np.testing.assert_allclose(weights[:, 0], 0.1)
    assert weights[:, 1:].sum() == 0
    with pytest.raises(ValueError):
        Config(symmetry=True)


@pytest.mark.parametrize("lam", [-0.1, 0.2, 1.0, float("nan")])
def test_unregistered_lambda_is_rejected(lam):
    with pytest.raises(ValueError):
        Config(lam=lam)


def test_nonfinite_update_and_corrupt_checkpoint_are_rejected(tmp_path):
    with pytest.raises(FloatingPointError):
        trace_update(
            np.zeros((17, 2), np.float32), np.zeros((1, 17), np.int64), 0, np.nan, 0.1, np.ones(1)
        )
    model = TraceTuple()
    model.weights[0, 0] = np.inf
    with pytest.raises(FloatingPointError):
        model.save(tmp_path / "nan.npz")
    model.weights[0, 0] = 0
    path = tmp_path / "valid.npz"
    model.save(path)
    with np.load(path) as data:
        info = json.loads(str(data["metadata"]))
        weights = data["weights"]
    info["patterns"][0][0] = 15
    corrupt = tmp_path / "corrupt.npz"
    np.savez_compressed(corrupt, weights=weights, metadata=json.dumps(info))
    with pytest.raises(ValueError):
        TraceTuple.load(corrupt)


def test_adjusted_critical_values_and_crossed_intervals():
    assert critical(9, 0.975) == pytest.approx(t95_critical(9))
    assert critical(4, 0.9875) == pytest.approx(t4_quantile(0.9875))
    rng = np.random.default_rng(5)
    before = rng.integers(2, size=(10, 200))
    after = rng.integers(2, size=(10, 200))
    result = contrast(after, before, resamples=1000)
    assert result["independent_units"] == 10 and result["degrees_of_freedom"] == 9
    assert result["mean_difference"] == pytest.approx((after - before).mean())
    for kind in ("seed_t", "crossed_bootstrap"):
        adjusted = result["intervals"]["bonferroni97_5"][kind]
        nominal = result["intervals"]["nominal95"][kind]
        assert adjusted[0] <= nominal[0] <= nominal[1] <= adjusted[1]
    with pytest.raises(ValueError):
        contrast(after.T, before.T, resamples=100)


@pytest.mark.parametrize(
    "change",
    [
        {"lambdas": [0.3, 0.5]},
        {"horizon": 64},
        {"alpha": 0.05},
        {"validation_seeds": [82000, 82099]},
        {"maximum_main_learning_games": 2000000},
        {"pilot_gate": "win rate > baseline"},
    ],
)
def test_fixed_protocol_rejects_changes(change):
    from pathlib import Path

    plan = json.loads(Path("configs/phase3c-plan.json").read_text())
    validate(plan)
    plan.update(change)
    with pytest.raises(ValueError):
        validate(plan)


@pytest.mark.parametrize(
    "mean,lower,positive,expected",
    [
        (0.1, 0.02, 9, "A"),
        (0.01, -0.01, 8, "C"),
        (-0.01, -0.04, 2, "B"),
        (0.1, 0.02, 7, "C"),
    ],
)
def test_primary_verdict_uses_adjusted_intervals_and_consistency(mean, lower, positive, expected):
    result = {
        "mean_difference": mean,
        "positive_seeds": positive,
        "intervals": {
            "bonferroni97_5": {"seed_t": [lower, 0.2], "crossed_bootstrap": [lower, 0.2]}
        },
    }
    assert verdict(result) == expected


@pytest.mark.parametrize("ending", ["won", "game_over", "truncated"])
def test_small_controlled_environment_checks_new_play_terminal_and_reward_alignment(
    monkeypatch, ending
):
    from learning_2048_phase3c.kernel import play

    after = np.zeros(16, np.int8)
    after[0] = 11 if ending == "won" else 1
    boards = np.tile(after, (4, 1))
    calls = 0

    def candidates(*_):
        nonlocal calls
        calls += 1
        legal = np.array([ending != "game_over" or calls == 1, False, False, False])
        return boards.copy(), np.array([8 if calls == 1 else 12, 0, 0, 0]), legal

    monkeypatch.setattr(old, "candidates", candidates)
    weights = np.ones((17, 12**4), np.float32)
    packed, rewards = line_tables()
    score, _, length, terminated, won, error, _, writes = play.py_func(
        weights, packed, rewards, np.full((3, 2), 0.1), np.array([0.1]), 0.1, 0.8, 32
    )
    assert score == 8 and length == 1 and writes == 17
    assert won == (ending == "won")
    assert terminated == (ending != "truncated")
    # At a time limit, next reward 12 + V=17 gives delta=12, without adding current reward 8.
    assert error == pytest.approx(12 if ending == "truncated" else 17)
    assert old.value(weights, after) == pytest.approx(18.2 if ending == "truncated" else 15.3)


@pytest.mark.parametrize("constant_value,declines", [(0.0, False), (1000.0, True)])
def test_readonly_diagnostic_detects_immediate_win_declined_for_higher_q(
    monkeypatch, constant_value, declines
):
    monkeypatch.syspath_prepend("scripts")
    from diagnose_phase3c import inspect

    board = np.array([10, 10, 1, 0] + [0] * 12, np.int8)
    weights = np.full((17, 12**4), constant_value, np.float32)
    boards, gains, legal = old.candidates(board, *line_tables())
    q = old.action_values(weights, boards, gains, legal)
    actions = np.array([np.argmax(q)], np.int8)
    before = weights.copy()
    score, maximum, opportunities, declined, strict, gap = inspect(
        weights, *line_tables(), np.full((3, 2), 0.1), actions, board
    )
    assert opportunities == 1 and declined == int(declines) and strict == int(declines)
    assert maximum == (1024 if declines else 2048)
    assert score == (0 if declines else 2048)
    assert gap == (14952 if declines else 0)
    np.testing.assert_array_equal(weights, before)


def test_diagnostic_replay_matches_full_saved_policy_trajectory(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from diagnose_phase3c import inspect

    model = TraceTuple()
    record = model.episode(81000)
    chance = np.random.default_rng(81000).random((model.config.max_steps + 2, 2))
    actual = inspect(model.weights, *line_tables(), chance, np.array(record["actions"], np.int8))
    assert actual[0] == record["score"] and actual[1] == record["max_tile"]
