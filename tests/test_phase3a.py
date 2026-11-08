import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase3a.experiment import (
    save_record,
    smoke,
    source_model,
    train_segment,
    weight_hash,
)
from learning_2048_phase3a.model import load_extended
from learning_2048_phase3a.protocol import validate_plan
from learning_2048_phase14.model import Config, NTuple
from learning_2048_phase14.protocol import sha, write_json


@pytest.fixture
def baseline(tmp_path):
    model = NTuple()
    model.games = model.steps = model.updates = 50000
    path = tmp_path / "old/game-050000.npz"
    path.parent.mkdir()
    checksum = model.save(path)
    write_json(
        path.with_name("checkpoint-050000.json"),
        {"games": 50000, "steps": 50000, "updates": 50000, "model_sha256": checksum},
    )
    return model, path


def test_extension_preserves_episode_and_update_implementation_and_legacy_limit(baseline, tmp_path):
    model, _ = baseline
    model.games = model.steps = model.updates = 75000
    path = tmp_path / "game-075000.npz"
    save_record(model, path, parent_sha256="test-parent")
    restored = load_extended(path)
    assert type(restored) is NTuple
    assert restored.episode.__func__ is NTuple.episode
    assert restored.config == model.config and restored.games == 75000
    np.testing.assert_array_equal(restored.weights, model.weights)
    with pytest.raises(ValueError, match="resume progress"):
        NTuple.load(path)


def test_100k_roundtrip_readonly_evaluation_and_no_overwrite(baseline, tmp_path):
    model, _ = baseline
    model.games = model.steps = model.updates = 100000
    path = tmp_path / "game-100000.npz"
    save_record(model, path, parent_sha256="test")
    restored = load_extended(path)
    before = weight_hash(restored)
    assert restored.episode(81000) == model.episode(81000)
    assert restored.games == 100000 and weight_hash(restored) == before
    with pytest.raises(FileExistsError):
        save_record(model, path, parent_sha256="test")


def test_episode_boundary_resume_is_bit_exact_and_ignores_global_rng(baseline, tmp_path):
    continuous, _ = baseline
    split = NTuple(continuous.config)
    split.games, split.steps, split.updates = 50000, 50000, 50000
    for _ in range(3):
        assert continuous.episode(
            continuous.config.seed + continuous.games, learning=True
        ) == split.episode(split.config.seed + split.games, learning=True)
    path = tmp_path / "game-050003.npz"
    save_record(split, path, parent_sha256="test")
    restored = load_extended(path)
    # Perturb both global RNGs, restoring them so unrelated tests remain isolated.
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        for _ in range(4):
            np.random.random(100)
            random.random()
            expected = continuous.episode(continuous.config.seed + continuous.games, learning=True)
            np.random.random(30)
            random.random()
            actual = restored.episode(restored.config.seed + restored.games, learning=True)
            assert expected == actual
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    np.testing.assert_array_equal(continuous.weights, restored.weights)
    assert continuous.config.alpha == restored.config.alpha == 0.1
    assert (continuous.games, continuous.steps, continuous.updates) == (
        restored.games,
        restored.steps,
        restored.updates,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"games": 100001},
        {"updates": 49999},
        {"gamma": 0.99},
        {"radix": 16},
        {"dtype": "float64"},
    ],
)
def test_extended_loader_rejects_incompatible_state(baseline, tmp_path, change):
    model, _ = baseline
    path = tmp_path / "game-bad.npz"
    save_record(model, path, parent_sha256="test")
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    metadata.update(change)
    with path.open("wb") as handle:
        np.savez_compressed(handle, weights=model.weights, metadata=json.dumps(metadata))
    sidecar = path.with_name("checkpoint-bad.json")
    record = json.loads(sidecar.read_text())
    record["model_sha256"] = sha(path)
    sidecar.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load_extended(path)


def test_checkpoint_checksum_and_next_episode_seed_protected(baseline, tmp_path):
    model, _ = baseline
    path = tmp_path / "game-050000.npz"
    save_record(model, path, parent_sha256="test")
    with pytest.raises(ValueError, match="next reserved"):
        load_extended(path).episode(81000, learning=True)
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_extended(path)


@pytest.mark.parametrize(
    "changes",
    [
        {"validation_seeds": [72000, 72099]},
        {"validation_seeds": [71000, 71049]},
        {"training_seeds": [1300000000] * 5},
        {"alpha": 0.05},
        {"symmetry": True},
        {"checkpoints": [50000, 150000]},
        {"memory_mib": 1024},
        {"segment_seconds": 1200},
    ],
)
def test_protocol_freezes_domains_hyperparameters_and_budgets(changes):
    plan = json.loads(Path("configs/phase3a-plan.json").read_text())
    plan.update(changes)
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_source_config_check_and_five_seed_smoke(baseline, tmp_path):
    _, path = baseline
    plan = json.loads(Path("configs/phase3a-plan.json").read_text())
    registration = {"sources": {}}
    for seed in plan["training_seeds"]:
        folder = tmp_path / f"source-{seed}"
        folder.mkdir()
        model = NTuple(Config(seed=seed))
        model.games = model.steps = model.updates = 50000
        src = folder / "game-050000.npz"
        checksum = model.save(src)
        write_json(
            folder / "checkpoint-050000.json",
            {"model_sha256": checksum, "games": 50000, "steps": 50000, "updates": 50000},
        )
        registration["sources"][str(seed)] = {
            "model": src.as_posix(),
            "model_sha256": checksum,
            "expected_config": asdict(model.config),
        }
    smoke(tmp_path, plan, registration)
    gate = json.loads((tmp_path / "smoke-gate.json").read_text())
    assert gate["passed"] and len(gate["seeds"]) == 5
    assert all(v["bit_exact_weights_actions_and_counters"] for v in gate["seeds"].values())
    registration["sources"]["1300000000"]["expected_config"]["alpha"] = 0.05
    with pytest.raises(ValueError, match="config differs"):
        source_model(registration, 1300000000)
    assert path.exists()


def test_resource_abort_retains_failure_log_and_never_overwrites_source(
    baseline, tmp_path, monkeypatch
):
    model, source = baseline
    before = sha(source)
    folder = tmp_path / "run"
    folder.mkdir()
    save_record(model, folder / "game-050000.npz", parent_sha256=before)
    plan = json.loads(Path("configs/phase3a-plan.json").read_text())
    clone = load_extended(folder / "game-050000.npz")
    import hashlib

    first = []
    for _ in range(10):
        r = clone.episode(clone.config.seed + clone.games, learning=True)
        first.append(hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest())

    def stop(_):
        raise RuntimeError("budget test")

    monkeypatch.setattr("learning_2048_phase3a.experiment.Guard.check", stop)
    with pytest.raises(RuntimeError, match="budget"):
        train_segment(model, folder, 75000, [81000, 81001], plan, first)
    log = next(folder.glob("episodes-*.jsonl"))
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert records[-1]["event"] == "aborted" and records[-1]["traceback"]
    assert sha(source) == before and not (folder / "game-075000.npz").exists()


def test_completed_segments_are_skipped_on_restart_without_overwrite(
    baseline, tmp_path, monkeypatch
):
    from learning_2048_phase3a.experiment import train

    model, source = baseline
    root = tmp_path / "study"
    folder = root / f"seed-{model.config.seed}"
    folder.mkdir(parents=True)
    registration = {
        "sources": {
            str(model.config.seed): {
                "model": source.as_posix(),
                "model_sha256": sha(source),
                "expected_config": asdict(model.config),
            }
        }
    }
    write_json(
        root / "smoke-gate.json",
        {"passed": True, "seeds": {str(model.config.seed): {"episode_sha256": []}}},
    )
    for game in (50000, 75000, 100000):
        model.games = model.steps = model.updates = game
        save_record(model, folder / f"game-{game:06d}.npz", parent_sha256=sha(source))
    for start, end in ((50000, 75000), (75000, 100000)):
        write_json(folder / f"segment-{start:06d}-{end:06d}.json", {"complete": True})
    before = {p.name: sha(p) for p in folder.iterdir()}
    plan = json.loads(Path("configs/phase3a-plan.json").read_text())
    plan["training_seeds"] = [model.config.seed]

    def fail_if_called(*_):
        raise AssertionError("Completed work should not be retrained")

    monkeypatch.setattr("learning_2048_phase3a.experiment.train_segment", fail_if_called)
    train(root, plan, registration)
    assert before == {p.name: sha(p) for p in folder.iterdir()}


def test_primary_intervals_use_learning_seeds_and_multiplicity():
    import importlib.util

    spec = importlib.util.spec_from_file_location("analysis3a", "scripts/analyze_phase3a.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    plan = json.loads(Path("configs/phase3a-plan.json").read_text())
    baseline = np.zeros((5, 200))
    after = np.repeat(np.array([10.0, 20.0, 30.0, 40.0, 50.0])[:, None], 200, axis=1)
    result = analysis.contrast(after, baseline, plan, primary=True)
    assert result["mean_difference"] == 30
    assert result["learning_seed_sample_std"] == pytest.approx(np.sqrt(250))
    assert result["adjusted_seed_t95"][0] < result["learning_seed_t_ci95_df4"][0]
    assert result["adjusted_seed_t95"][1] > result["learning_seed_t_ci95_df4"][1]
    assert result["positive_seed_count"] == 5 and result["family_size"] == 2
    assert len(result["paired_differences"]) == 5
    assert len(result["paired_differences"][0]) == 200


def test_metrics_record_score_distribution_and_tile_reach_rates():
    import importlib.util

    spec = importlib.util.spec_from_file_location("metrics3a", "scripts/analyze_phase3a.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    episodes = [
        {"score": s, "length": 100, "truncated": False, "max_tile": t}
        for s, t in [(100, 256), (200, 512), (300, 1024), (400, 2048)]
    ]
    result = analysis.metrics(episodes)
    assert result["mean_score"] == result["median_score"] == 250
    assert result["reach_rates"] == {"512": 0.75, "1024": 0.5, "2048": 0.25}
    assert result["score_quantiles"]["p05"] == 115
