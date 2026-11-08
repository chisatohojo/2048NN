import json
from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase3d import kernel
from learning_2048_phase3d.model import BonusTuple, Config, load_policy, rollout
from learning_2048_phase3d.protocol import validate
from learning_2048_phase3d.reward import transition
from learning_2048_phase3d.statistics import contrast, verdict
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import line_tables
from learning_2048_phase14.model import Config as OldConfig
from learning_2048_phase14.model import NTuple

LEGACY_KEYS = (
    "seed",
    "score",
    "max_tile",
    "length",
    "terminated",
    "truncated",
    "won",
    "game_over",
    "td_abs_mean",
    "actions",
)


@pytest.mark.parametrize("steps", [1, 37, 2000])
def test_zero_bonus_bit_exact_legacy_training_and_trajectory(steps):
    model = BonusTuple(Config(bonus=0, max_steps=steps))
    base = NTuple(OldConfig(max_steps=steps))
    for _ in range(20):
        seed = model.config.seed + model.games
        actual = model.episode(seed, learning=True)
        assert {k: actual[k] for k in LEGACY_KEYS} == base.episode(seed, learning=True)
        np.testing.assert_array_equal(model.weights, base.weights)
        assert model.weights.tobytes() == base.weights.tobytes()
        assert actual["learning_reward"] == actual["score"]
        assert actual["bonus_reward"] == actual["bonus_events"] == 0
    assert (model.games, model.steps, model.updates) == (base.games, base.steps, base.updates)


@pytest.mark.parametrize(
    "before,after,moved,paid,expected",
    [
        (10, 11, True, False, 4096),
        (10, 12, True, False, 4096),
        (10, 11, False, False, 0),
        (10, 11, True, True, 0),
        (11, 12, True, False, 0),
        (9, 10, True, False, 0),
    ],
)
def test_first_bonus_only_actual_legal_crossing(before, after, moved, paid, expected):
    reward, extra, newpaid = transition(2048, before, after, moved, paid, 4096)
    assert extra == expected and reward == 2048 + expected
    if extra:
        assert newpaid
        assert transition(4096, 10, 12, True, newpaid, 4096)[:2] == (4096, 0)


def test_reward_preview_does_not_pay_and_bonus_is_not_forced_win_rule():
    board = np.array([10, 10, 1, 0] + [0] * 12, np.int8)
    boards, gains, legal = old.candidates(board, *line_tables())
    weights = np.zeros((17, 12**4), np.float32)
    q = kernel.values(weights, board, boards, gains, legal, 4096)
    assert np.max(q) == 6144
    # Large learned nonterminal value can still outweigh the finite bonus.
    weights.fill(1000)
    q = kernel.values(weights, board, boards, gains, legal, 4096)
    assert np.max(boards[int(np.argmax(q))]) < 11
    assert transition(2048, 10, 11, True, False, 4096)[1] == 4096


def test_pre_win_backup_updates_preceding_afterstate_with_bonus():
    weights = np.zeros((17, 12**4), np.float32)
    board = np.array([10, 10, 1, 0] + [0] * 12, np.int8)
    boards, gains, legal = old.candidates(board, *line_tables())
    q = kernel.values(weights, board, boards, gains, legal, 4096)
    previous = np.array([1, 0, 0, 0] + [0] * 12, np.int8)
    delta = old.update(weights, previous, old.td_target(q, False), 0.1)
    assert delta == 6144
    assert old.value(weights, previous) == pytest.approx(614.4)
    # Reward is not credited twice to the terminal afterstate's remaining value.
    assert old.td_target(q, True) == 0
    assert old.td_target(q, False, True) == 6144


@pytest.mark.parametrize("ending", ["won", "game_over", "truncated"])
def test_controlled_transition_terminal_and_time_limit(monkeypatch, ending):
    board = np.zeros(16, np.int8)
    board[0] = 11 if ending == "won" else 1
    calls = 0

    def candidates(*_):
        nonlocal calls
        calls += 1
        legal = np.array([ending != "game_over" or calls == 1, False, False, False])
        return np.tile(board, (4, 1)), np.array([2048 if ending == "won" else 8, 0, 0, 0]), legal

    monkeypatch.setattr(old, "candidates", candidates)
    w = np.zeros((17, 12**4), np.float32)
    result = kernel.play.py_func(
        w, *line_tables(), np.full((3, 2), 0.1), np.array([0.1]), 0.1, 4096, True
    )
    assert result[0] == (2048 if ending == "won" else 8)
    assert result[3] == (ending != "truncated")
    assert result[7:9] == ((4096, 1) if ending == "won" else (0, 0))
    assert result[5] == (8 if ending == "truncated" else 0)


@pytest.mark.parametrize("bonus", [0, 4096])
def test_saved_policy_resume_reward_ledger_and_inference_no_reward_input(tmp_path, bonus):
    model = BonusTuple(Config(bonus=bonus))
    for _ in range(10):
        model.episode(model.config.seed + model.games, learning=True)
    path = tmp_path / "model.npz"
    model.save(path)
    restored = BonusTuple.load(path)
    for _ in range(10):
        seed = model.config.seed + model.games
        assert model.episode(seed, learning=True) == restored.episode(seed, learning=True)
        np.testing.assert_array_equal(model.weights, restored.weights)
        assert model.learning_reward_sum == restored.learning_reward_sum
    before = (model.weights.copy(), model.games, model.learning_reward_sum)
    assert model.episode(91900, diagnostics=True) == restored.episode(91900, diagnostics=True)
    np.testing.assert_array_equal(model.weights, before[0])
    assert (model.games, model.learning_reward_sum) == before[1:]
    with pytest.raises(FileExistsError):
        model.save(path)
    if bonus == 0:
        base = NTuple()
        base.weights[:] = model.weights
        actual = model.episode(91900)
        assert {k: actual[k] for k in LEGACY_KEYS} == base.episode(91900)


def test_existing_model_can_use_readonly_diagnostic_rollout():
    base = NTuple()
    expected = base.episode(81000)
    actual = rollout(base, 81000, diagnostics=True)
    assert {k: actual[k] for k in LEGACY_KEYS} == expected
    assert actual["first_1024_step"] is None or actual["first_1024_step"] <= actual["length"]


def test_legacy_file_loader_preserves_original_policy_class(tmp_path):
    base = NTuple()
    path = tmp_path / "legacy.npz"
    base.save(path)
    restored = load_policy(path)
    assert type(restored) is NTuple
    assert restored.episode(91900) == base.episode(91900)


@pytest.mark.parametrize(
    "change",
    [
        {"bonus": 8192},
        {"validation_seeds": [82000, 82499]},
        {"alpha": 0.05},
        {"checkpoints": [10000, 25000, 100000]},
        {"practical_improvement": 0.01},
    ],
)
def test_protocol_rejects_reward_seed_and_posthoc_changes(change):
    p = json.loads(Path("configs/phase3d-plan.json").read_text())
    validate(p)
    p.update(change)
    with pytest.raises(ValueError):
        validate(p)


def test_numeric_extremes_and_corrupt_progress_rejected(tmp_path):
    model = BonusTuple()
    model.weights.fill(np.float32(1e7))
    with pytest.raises(FloatingPointError):
        model.action_values([2, 2] + [0] * 14)
    model.weights[0, 0] = np.inf
    with pytest.raises(FloatingPointError):
        model.save(tmp_path / "nan.npz")
    model = BonusTuple()
    path = tmp_path / "valid.npz"
    model.save(path)
    with np.load(path) as data:
        info = json.loads(str(data["metadata"]))
        w = data["weights"]
    info["state"]["bonus_sum"] = 4096
    target = tmp_path / "bad.npz"
    np.savez_compressed(target, weights=w, metadata=json.dumps(info))
    with pytest.raises(ValueError):
        BonusTuple.load(target)


def test_statistics_learning_and_game_uncertainty_and_five_point_threshold():
    rng = np.random.default_rng(10)
    a = rng.integers(2, size=(10, 500))
    b = rng.integers(2, size=(10, 500))
    result = contrast(a, b, resamples=1000)
    assert result["independent_learning_seeds"] == 10 and result["degrees_of_freedom"] == 9
    assert result["mean_difference"] == pytest.approx((a - b).mean())
    assert len(result["game_only_bootstrap_ci95"]) == 2
    with pytest.raises(ValueError):
        contrast(a.T, b.T, resamples=100)
    assert verdict({"seed_t_ci95": [0.06, 0.1], "crossed_bootstrap_ci95": [0.051, 0.11]})[
        "practical_5pp_supported"
    ]
    assert not verdict({"seed_t_ci95": [0.01, 0.08], "crossed_bootstrap_ci95": [0.02, 0.1]})[
        "practical_5pp_supported"
    ]


def test_legacy_protection_never_hash_reads_final_dataset_content(tmp_path, monkeypatch):
    import learning_2048_phase3d.protocol as protocol

    monkeypatch.chdir(tmp_path)
    final = Path("artifacts/baselines/final.json")
    final.parent.mkdir(parents=True)
    final.write_text("content must not be opened by the protection workflow")
    allowed = Path("runs/phase3c/model.bin")
    allowed.parent.mkdir(parents=True)
    allowed.write_bytes(b"allowed model")
    original = protocol.sha

    def guarded(path):
        assert Path(path) != final
        return original(path)

    monkeypatch.setattr(protocol, "sha", guarded)
    manifest = protocol.inventory()
    assert "sha256" not in manifest[final.as_posix()]
    assert "sha256" in manifest[allowed.as_posix()]
    protocol.check_legacy(manifest)
    final.write_text("changed metadata")
    with pytest.raises(AssertionError):
        protocol.check_legacy(manifest)
