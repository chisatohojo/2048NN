import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from learning_2048.training.config import TrainConfig
from learning_2048.training.observation import encode_board
from learning_2048.training.runtime import configure_cpu
from learning_2048.training.wrappers import LearningWrapper
from learning_2048_phase11.agent import MaskedDQN
from learning_2048_phase11.legal import observation_mask
from learning_2048_phase12.model import weight_hash
from learning_2048_phase13.diagnostics import FixedPriority, greedy
from learning_2048_phase13.experiment import load_verified, run_group
from learning_2048_phase13.model import CONDITIONS, StudyConfig, StudyDQN, decode, encode, targets
from learning_2048_phase13.protocol import effect, t4_quantile, validate_plan


def cfg(condition="baseline"):
    train = TrainConfig(
        seed=700_000_000,
        total_timesteps=64,
        eval_freq=32,
        learning_starts=8,
        batch_size=8,
        buffer_size=128,
        hidden_sizes=(16,),
        torch_threads=1,
        max_episode_steps=32,
        max_invalid_streak=4,
    )
    return StudyConfig(train, condition)


def test_representations_preserve_all_tile_values_and_differ_only_by_scale():
    for exponent in range(1, 63):
        raw = np.array([0, 2, 4, 2048, 2**exponent] + [0] * 11, dtype=np.int64)
        a0, a1 = encode(raw, "baseline"), encode(raw, "log2")
        np.testing.assert_array_equal(a1, a0 * 16)
        np.testing.assert_array_equal(decode(a0, "baseline"), raw)
        np.testing.assert_array_equal(decode(a1, "log2"), raw)
        assert a1[0] == 0 and a1[1] == 1 and a1[3] == 11
    with pytest.raises(ValueError):
        encode([1] * 16, "log2")
    with pytest.raises(ValueError):
        decode([float("nan")] * 16, "log2")


def test_double_dqn_uses_online_legal_selection_then_target_evaluation():
    rewards = torch.tensor([1.0, 1.0, 1.0])
    ended = torch.tensor([False, False, True])
    online = torch.tensor([[8.0, 999.0, 3.0, 4.0]] * 3)
    target = torch.tensor([[2.0, 999.0, 9.0, 4.0]] * 3)
    masks = torch.tensor([[True, False, True, False], [True, False, True, False], [False] * 4])
    standard = targets(rewards, ended, target, masks, 0.9)
    double = targets(rewards, ended, target, masks, 0.9, online_q=online)
    torch.testing.assert_close(standard, torch.tensor([9.1, 9.1, 1.0]))
    torch.testing.assert_close(double, torch.tensor([2.8, 2.8, 1.0]))
    # Both nonterminal and truncated transitions bootstrap; true termination does not.
    with pytest.raises(ValueError):
        targets(rewards, torch.zeros(3, dtype=torch.bool), target, masks, 0.9, online_q=online)


def test_baseline_update_is_numerically_identical_to_earlier_dqn():
    configure_cpu(1)
    config = cfg()
    old, new = MaskedDQN(config), StudyDQN(config)
    env = LearningWrapper(config.train, training=True)
    obs = env.reset()[0]
    rng = np.random.default_rng(12)
    for _ in range(32):
        action = int(rng.choice(np.flatnonzero(observation_mask(obs))))
        following, reward, ended, cut, _ = env.step(action)
        old.observe(obs, action, reward, following, ended, cut)
        new.observe(obs, action, reward, following, ended, cut)
        obs = env.reset()[0] if ended or cut else following
    assert weight_hash(old) == weight_hash(new)
    for name, value in old.target.state_dict().items():
        assert torch.equal(value, new.target.state_dict()[name])


@pytest.mark.parametrize("condition", CONDITIONS)
def test_checkpoint_metadata_inference_and_resume(condition, tmp_path):
    configure_cpu(1)
    model = StudyDQN(cfg(condition))
    env = LearningWrapper(model.config.train, training=True)
    obs = env.reset()[0]
    for _ in range(16):
        action = model.act(obs)
        following, reward, ended, cut, _ = env.step(action)
        model.observe(obs, action, reward, following, ended, cut)
        obs = env.reset()[0] if ended or cut else following
    file = tmp_path / "model.pt"
    model.save(file, env, obs)
    loaded, state = StudyDQN.load_checkpoint(file, expected_condition=condition, resume=True)
    np.testing.assert_array_equal(model.q_values(obs), loaded.q_values(obs))
    assert loaded.replay.size == 16 and loaded.updates == model.updates
    with pytest.raises(ValueError, match="mismatch"):
        StudyDQN.load_checkpoint(
            file, expected_condition="double" if condition != "double" else "log2"
        )
    state["config"]["network_input_scale"] = 999
    corrupt = tmp_path / "bad-metadata.pt"
    torch.save(state, corrupt)
    with pytest.raises(ValueError, match="metadata"):
        StudyDQN.load_checkpoint(corrupt)


def test_older_checkpoint_requires_original_loader_and_combined_condition_is_forbidden(tmp_path):
    file = tmp_path / "old.pt"
    torch.save({"schema_version": 1, "config": {"train": {}}}, file)
    with pytest.raises(ValueError, match="original loader"):
        StudyDQN.load_checkpoint(file)
    with pytest.raises(ValueError):
        StudyConfig(cfg().train, "log2+double")


def test_same_weights_input_adapter_and_initial_double_policy():
    raw = np.array([2, 4, 8, 16] + [0] * 12, dtype=np.int64)
    obs = encode_board(raw)
    models = {name: StudyDQN(cfg(name)) for name in CONDITIONS}
    assert len({weight_hash(m) for m in models.values()}) == 1
    np.testing.assert_array_equal(models["baseline"].q_values(obs), models["double"].q_values(obs))
    with torch.no_grad():
        expected = models["log2"].online(torch.as_tensor(encode(raw, "log2"))[None]).numpy()[0]
    np.testing.assert_array_equal(models["log2"].q_values(obs), expected)


def test_priority_diagnosis_only_and_rotation_action_mapping():
    obs = encode_board(np.array([2] + [0] * 15, dtype=np.int64))
    priority = FixedPriority((0, 3, 2, 1))
    assert greedy(priority, obs) == 2  # Up/left cannot move; down has priority over right.
    board = np.array([0, 2, 4, 8, 2, 0, 0, 0] + [0] * 8, dtype=np.int64).reshape(4, 4)
    mask = observation_mask(encode_board(board.reshape(16)))
    for turns in (1, 2, 3):
        rotated = observation_mask(encode_board(np.rot90(board, turns).reshape(16)))
        np.testing.assert_array_equal(rotated, np.roll(mask, -turns))
    with pytest.raises(ValueError):
        FixedPriority((0, 0, 1, 2))


@pytest.fixture(scope="module")
def group(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("phase13")
    result = run_group(cfg().train, [61000, 61001, 61002, 61003], [0, 32, 64], tmp_path / "study")
    return tmp_path / "study", result


def test_three_condition_group_initialization_gradients_and_no_evaluation_updates(group):
    folder, result = group
    assert len(set(result["initial_weights"].values())) == 1
    assert len(set(result["updates"].values())) == 1
    assert all(n > 0 for n in result["updates"].values())
    for name in CONDITIONS:
        records = [
            json.loads(s) for s in (folder / f"{name}-updates.jsonl").read_text().splitlines()
        ]
        assert all(
            np.isfinite(r["loss"]) and r["gradient_norm_after_clip"] <= 10.001 for r in records
        )
        loaded, _ = load_verified(folder / f"{name}-000000064.pt", expected_condition=name)
        assert loaded.steps == 64


def test_t_intervals_multiplicity_adjustment_and_paired_effects():
    assert t4_quantile(0.975) == pytest.approx(2.776445105, rel=1e-8)
    data = np.repeat(np.arange(1, 6)[:, None], 10, axis=1)
    result = effect(data, np.zeros_like(data), family=2, resamples=200)
    nominal = result["learning_seed_t_ci95_df4"]
    adjusted = result["familywise95_t_interval"]
    assert adjusted[0] < nominal[0] and adjusted[1] > nominal[1]
    assert result["positive_seed_count"] == 5


@pytest.mark.parametrize(
    "change",
    [
        {"validation_seeds": [50000, 50099]},
        {"conditions": ["baseline", "log2+double"]},
        {"checkpoints": [0, 200000]},
        {"memory_mib": 2048},
        {"group_seconds": 9000},
        {"network": [256, 256]},
    ],
)
def test_protocol_protects_domains_one_factor_design_and_resources(change):
    plan = json.loads(Path("configs/phase13-plan.json").read_text())
    plan.update(change)
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_nonfinite_q_aborts_and_keeps_failure_log(tmp_path, monkeypatch):
    monkeypatch.setattr(StudyDQN, "q_values", lambda *args: np.full(4, np.nan))
    with pytest.raises(ValueError, match="finite"):
        run_group(cfg().train, [61000, 61001], [0, 64], tmp_path / "failed")
    records = [json.loads(s) for s in (tmp_path / "failed/events.jsonl").read_text().splitlines()]
    assert records[-1]["event"] == "aborted" and records[-1]["traceback"]


def test_analysis_exports_curves_and_paired_contrasts_from_synthetic_fixture(group, tmp_path):
    from learning_2048_phase13.protocol import provenance

    source, _ = group
    plan = json.loads(Path("configs/phase13-plan.json").read_text())
    plan["validation_seeds"] = [61000, 61003]
    root, output = tmp_path / "synthetic", tmp_path / "summary"
    root.mkdir()
    (root / "preregistered.json").write_text(json.dumps({"plan": plan, "runtime": provenance()}))
    (root / "legacy-inventory.json").write_text("{}")
    (root / "diagnostic").mkdir()
    (root / "diagnostic/summary.json").write_text("{}")
    for seed in plan["training_seeds"]:
        folder = root / f"seed-{seed}"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({"steps_per_condition": 100000}))
        for step in plan["checkpoints"]:
            data = json.loads(
                (source / f"validation-{0 if step == 0 else 64:09d}.json").read_text()
            )
            (folder / f"validation-{step:09d}.json").write_text(json.dumps(data))
        for condition in CONDITIONS:
            (folder / f"{condition}-updates.jsonl").write_bytes(
                (source / f"{condition}-updates.jsonl").read_bytes()
            )
    subprocess.run(
        [
            sys.executable,
            "scripts/analyze_phase13.py",
            "--root",
            str(root),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    summary = json.loads((output / "study-summary.json").read_text())
    assert not summary["reserved_final_seeds_used"]
    assert set(summary["validation_curves"]["100000"]["versus_baseline"]) == {"log2", "double"}
    assert (output / "learning-curves.png").read_bytes().startswith(b"\x89PNG")
