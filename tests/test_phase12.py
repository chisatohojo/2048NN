import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from learning_2048.training.config import TrainConfig
from learning_2048_phase12.experiment import load_verified, paired_run
from learning_2048_phase12.model import ControlledDQN, weight_hash
from learning_2048_phase12.protocol import ControlledConfig, ResourceGuard, validate_plan
from learning_2048_phase12.statistics import episode_metrics, paired_scores


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    output = tmp_path_factory.mktemp("phase12") / "paired"
    config = TrainConfig(
        seed=100_000_000,
        total_timesteps=64,
        eval_freq=32,
        learning_starts=8,
        buffer_size=128,
        batch_size=8,
        hidden_sizes=(16,),
        torch_threads=1,
        max_episode_steps=32,
        max_invalid_streak=4,
    )
    result = paired_run(config, [40000, 40001, 40002, 40003], [0, 32, 64], output)
    return output, config, result


def test_identical_initialization_and_only_C_updates(paired):
    folder, _, result = paired
    assert result["C_optimizer_updates"] > 0 and result["D_optimizer_updates"] == 0
    assert result["initial_weight_sha256"] == result["D_final_weight_sha256"]
    assert result["initial_weight_sha256"] != result["C_final_weight_sha256"]
    for step in (0, 32, 64):
        data = json.loads((folder / f"validation-{step:09d}.json").read_text())
        assert data["B"]["episodes"] == data["D"]["episodes"]
        if step == 0:
            assert data["B"]["episodes"] == data["C"]["episodes"]
        assert all(item["summary"]["invalid_moves"] == 0 for item in data.values())


def test_control_preserves_exploration_and_replay_exposure(paired):
    folder, _, _ = paired
    records = {}
    for role in ("C", "D"):
        records[role] = [
            json.loads(line) for line in (folder / f"{role}-updates.jsonl").read_text().splitlines()
        ]
    assert [(v["step"], v["epsilon"]) for v in records["C"]] == [
        (v["step"], v["epsilon"]) for v in records["D"]
    ]
    model, state = load_verified(folder / "D-000000064.pt")
    assert model.config.frozen and not state["optimizer"]["state"]
    assert state["replay"]["size"] == 64 and state["steps"] == 64


def test_controlled_checkpoint_roundtrip_and_corruption_rejection(paired, tmp_path):
    folder, _, _ = paired
    model, state = load_verified(folder / "C-000000064.pt")
    restored, _ = ControlledDQN.load_checkpoint(folder / "C-000000064.pt", resume=True)
    assert weight_hash(restored) == weight_hash(model)
    assert restored.replay.size == 64 and restored.updates == model.updates
    assert restored.optimizer.state
    observation = state["observation"]
    np.testing.assert_array_equal(model.q_values(observation), restored.q_values(observation))
    corrupt = tmp_path / "bad.pt"
    corrupt.write_bytes(b"invalid")
    corrupt.with_suffix(".json").write_text(json.dumps({"sha256": "bad"}))
    with pytest.raises(ValueError, match="integrity"):
        load_verified(corrupt)


def test_paired_statistics_have_exact_constant_effect_and_zero_control():
    before = np.arange(100, dtype=float).reshape(5, 20)
    effect = paired_scores(before + 10, before, resamples=200, seed=123)
    assert effect["mean_difference"] == 10
    assert effect["learning_seed_t_ci95_df4"] == [10, 10]
    assert effect["crossed_seed_game_bootstrap_ci95"] == [10, 10]
    null = paired_scores(before, before, resamples=200)
    assert null["paired_differences"] == np.zeros((5, 20)).tolist()
    assert null["crossed_seed_game_bootstrap_ci95"] == [0, 0]


def test_statistics_separate_learning_seed_variability_and_are_reproducible():
    before = np.zeros((5, 20))
    after = np.repeat(np.array([-20, -10, 0, 10, 20])[:, None], 20, axis=1)
    effect = paired_scores(after, before, resamples=500, seed=12)
    assert effect == paired_scores(after, before, resamples=500, seed=12)
    assert effect["learning_seed_sample_std"] == pytest.approx(
        np.std([-20, -10, 0, 10, 20], ddof=1)
    )
    low, high = effect["learning_seed_t_ci95_df4"]
    assert low < 0 < high
    assert all(v["game_difference_std"] == 0 for v in effect["per_learning_seed"])
    with pytest.raises(ValueError):
        paired_scores(np.zeros((5, 10)), np.zeros((5, 11)), resamples=200)


def test_metrics_include_medians_distribution_reaches_and_lengths(paired):
    folder, _, _ = paired
    result = json.loads((folder / "validation-000000000.json").read_text())["B"]
    metrics = episode_metrics(result)
    scores = [e["score"] for e in result["episodes"]]
    assert metrics["median_score"] == np.median(scores)
    assert set(metrics["tile_reach_rates"]) == {"128", "256", "512", "1024", "2048"}
    assert metrics["score_quantiles"]["p50"] == metrics["median_score"]


@pytest.mark.parametrize(
    "changes",
    [
        {"training_seeds": [1, 2, 3, 4, 5]},
        {"training_seeds": [100000000] * 5},
        {"final_start": 30000},
        {"validation_start": 20000},
        {"checkpoints": [0, 5000, 20000, 100000]},
        {"memory_limit_mib": 2048},
        {"seconds_per_pair": 10000},
    ],
)
def test_protocol_blocks_historical_seed_reuse_and_budget_expansion(changes):
    plan = json.loads(Path("configs/phase12-plan.json").read_text())
    plan.update(changes)
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_config_rejects_historical_validation_and_excess_steps(paired):
    _, train, _ = paired
    with pytest.raises(ValueError):
        ControlledConfig(train, (30000, 30001))
    with pytest.raises(ValueError):
        ControlledConfig(replace(train, total_timesteps=100000), (40000, 40001))


def test_resource_guards_stop_memory_growth_and_abnormal_duration(monkeypatch):
    guard = ResourceGuard()
    monkeypatch.setattr(
        guard.process, "memory_info", lambda: SimpleNamespace(rss=guard.initial + 300 * 1048576)
    )
    with pytest.raises(MemoryError):
        guard.check()
    timeout = ResourceGuard()
    timeout.started -= 1000
    with pytest.raises(TimeoutError):
        timeout.check()


def test_nan_aborts_and_keeps_logs(tmp_path, monkeypatch):
    def fail(self, observation):
        return np.full(4, np.nan)

    monkeypatch.setattr(ControlledDQN, "q_values", fail)
    config = TrainConfig(seed=100_000_000, total_timesteps=64, eval_freq=32, learning_starts=8)
    output = tmp_path / "aborted"
    with pytest.raises(ValueError, match="finite"):
        paired_run(config, [40000, 40001], [0, 64], output)
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "aborted" and events[-1]["traceback"]
    assert (output / "protocol.json").exists()


def test_final_gate_refuses_second_use_and_preserves_existing_output(tmp_path):
    final = tmp_path / "final"
    final.mkdir()
    sentinel = final / "sealed-selection.json"
    sentinel.write_text('{"sentinel": true}')
    result = subprocess.run(
        [sys.executable, "scripts/experiment_phase12.py", "final", "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0 and "FileExistsError" in result.stderr
    assert json.loads(sentinel.read_text()) == {"sentinel": True}


def test_analysis_pipeline_preserves_pairing_and_exports_figure(paired, tmp_path):
    # Synthetic fixture only: no held-out experiment data are used by this test.
    source, _, _ = paired
    records = json.loads((source / "validation-000000064.json").read_text())
    plan = json.loads(Path("configs/phase12-plan.json").read_text())
    plan.update(validation_games=4, final_games=4)
    root, output = tmp_path / "synthetic", tmp_path / "analysis"
    root.mkdir()
    (root / "preregistered.json").write_text(json.dumps({"plan": plan}))
    (root / "legacy-inventory.json").write_text("{}")
    final = root / "final"
    final.mkdir()
    (final / "completed.json").write_text("{}")
    (final / "sealed-selection.json").write_text("{}")
    for seed in plan["training_seeds"]:
        folder = root / f"seed-{seed}"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({"steps_per_arm": 50000}))
        for step in plan["checkpoints"]:
            (folder / f"validation-{step:09d}.json").write_text(json.dumps(records))
        for role, original in (("B", "B"), ("C_fixed", "C"), ("D", "D"), ("C_selected", "C")):
            record = deepcopy(records[original])
            for i, episode in enumerate(record["episodes"]):
                episode["seed"] = 50000 + i
            (final / f"{seed}-{role}.json").write_text(json.dumps(record))
    record = deepcopy(records["A"])
    for i, episode in enumerate(record["episodes"]):
        episode["seed"] = 50000 + i
    (final / "A.json").write_text(json.dumps(record))
    subprocess.run(
        [
            sys.executable,
            "scripts/analyze_phase12.py",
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
    assert summary["final_effects"]["D_minus_B"]["mean_difference"] == 0
    assert (output / "learning-contribution.png").read_bytes().startswith(b"\x89PNG")
