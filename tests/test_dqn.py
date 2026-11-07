import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from learning_2048.training.checkpoint import inspect_checkpoint, load_checkpoint
from learning_2048.training.config import FINAL_SEEDS, VALIDATION_SEEDS, TrainConfig
from learning_2048.training.evaluation import evaluate_policy
from learning_2048.training.runner import train_run
from learning_2048.training.runtime import configure_cpu


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("dqn")
    config = TrainConfig(
        total_timesteps=64,
        eval_freq=32,
        learning_starts=8,
        buffer_size=128,
        batch_size=8,
        hidden_sizes=(16,),
        max_episode_steps=16,
        max_invalid_streak=4,
        torch_threads=1,
    )
    configure_cpu(1)
    uninterrupted = train_run(config, root / "full")
    paused = train_run(config, root / "paused", stop_at=32)
    resumed = train_run(config, root / "resumed", resume=root / "paused/latest.json")
    return root, config, uninterrupted, paused, resumed


def test_checkpoint_resume_matches_uninterrupted_training(experiment):
    root, _, full, paused, resumed = experiment
    assert paused["status"] == "paused" and paused["timesteps"] == 32
    assert full["timesteps"] == resumed["timesteps"] == 64
    a, _, sa = load_checkpoint(root / "full/latest.json", resume=True)
    b, _, sb = load_checkpoint(root / "resumed/latest.json", resume=True)
    for name, tensor in a.policy.state_dict().items():
        assert torch.equal(tensor, b.policy.state_dict()[name]), name
    assert a._n_updates == b._n_updates
    assert a.exploration_rate == b.exploration_rate
    for parameter, state in a.policy.optimizer.state_dict()["state"].items():
        for key, value in state.items():
            restored = b.policy.optimizer.state_dict()["state"][parameter][key]
            assert (
                torch.equal(value, restored)
                if isinstance(value, torch.Tensor)
                else value == restored
            )
    for name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
        # Compare only initialized entries of replay arrays.
        np.testing.assert_array_equal(
            getattr(a.replay_buffer, name)[:64], getattr(b.replay_buffer, name)[:64]
        )
    assert a.replay_buffer.pos == b.replay_buffer.pos == 64
    np.testing.assert_array_equal(a._last_obs, b._last_obs)
    assert sa["wrapper"] == sb["wrapper"]
    a.get_env().close()
    b.get_env().close()


def test_saved_best_and_latest_are_distinct_and_inference_is_repeatable(experiment):
    root, config, *_ = experiment
    for pointer in ("best", "latest"):
        model, loaded_config, _ = load_checkpoint(root / f"full/{pointer}.json")
        assert config == loaded_config
        assert model.get_env() is None
        result = evaluate_policy(model, config)
        assert result["seeds"] == list(VALIDATION_SEEDS)
        assert result["episodes"] == evaluate_policy(model, config)["episodes"]
    records = [json.loads(line) for line in (root / "full/episodes.jsonl").read_text().splitlines()]
    assert records and all(r["seed"] >= config.seed for r in records)
    assert all(
        {"score", "max_tile", "won", "length", "learning_return", "raw_return"} <= r.keys()
        for r in records
    )
    validation = [
        json.loads(line) for line in (root / "full/validation.jsonl").read_text().splitlines()
    ]
    assert [r["timesteps"] for r in validation] == [32, 64]
    assert all(r["seeds"] == list(VALIDATION_SEEDS) for r in validation)


def test_evaluation_does_not_consume_training_global_rng(experiment):
    root, config, *_ = experiment
    model, _, _ = load_checkpoint(root / "full/latest.json")
    np.random.seed(123)
    torch.manual_seed(123)
    numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
    evaluate_policy(model, config)
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert evaluate_policy(None, config, split="final")["seeds"] == list(FINAL_SEEDS)
    with pytest.raises(ValueError):
        evaluate_policy(model, config, split="training")


def test_checkpoint_corruption_rejected_and_failed_run_logs_retained(experiment, tmp_path):
    root, config, *_ = experiment
    checkpoint, _, _ = inspect_checkpoint(root / "full/latest.json")
    import shutil

    corrupt = tmp_path / "corrupt"
    shutil.copytree(checkpoint, corrupt)
    with (corrupt / "replay.pkl").open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(corrupt, resume=True)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="config"):
        train_run(replace(config, reward_scale=0.5), output, resume=root / "paused/latest.json")
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "failed" and events[-1]["traceback"]
    with pytest.raises(FileExistsError):
        train_run(config, output)


def test_completed_experiment_can_resume_with_explicit_horizon_extension(experiment, tmp_path):
    root, config, *_ = experiment
    result = train_run(
        replace(config, total_timesteps=96), tmp_path / "extended", resume=root / "full/latest.json"
    )
    assert result["timesteps"] == 96 and result["invocation_steps"] == 32
    model, loaded, _ = load_checkpoint(tmp_path / "extended/latest.json", resume=True)
    assert loaded.total_timesteps == 96 and model.replay_buffer.pos == 96
    model.get_env().close()


def test_run_can_end_mid_episode_without_fabricating_episode_metrics(tmp_path):
    config = TrainConfig(
        total_timesteps=16,
        eval_freq=8,
        learning_starts=4,
        buffer_size=64,
        batch_size=8,
        hidden_sizes=(16,),
        torch_threads=1,
    )
    result = train_run(config, tmp_path / "partial")
    assert result["status"] == "completed"
    assert result["training_metrics"] == {"completed_episodes": 0}


def test_checkpoint_resume_in_fresh_process_matches_continuous_run(experiment, tmp_path):
    root, _, *_ = experiment
    output = tmp_path / "fresh-process"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "learning_2048.training.cli",
            "resume",
            "--checkpoint",
            str(root / "paused/latest.json"),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    expected, _, _ = load_checkpoint(root / "full/latest.json")
    actual, _, _ = load_checkpoint(output / "latest.json")
    for name, tensor in expected.policy.state_dict().items():
        assert torch.equal(tensor, actual.policy.state_dict()[name]), name
