import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_phase11_masked import config

from learning_2048.training.config import TrainConfig
from learning_2048_phase11.diagnostics import rollout
from learning_2048_phase11.training import load_selected, train_masked


class ConstantPolicy:
    def q_values(self, observation):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def test_diagnostics_measure_identical_board_repetitions_and_invalid_streak_end(tmp_path):
    result = rollout(
        ConstantPolicy(), TrainConfig(), [10000, 10001], trace_path=tmp_path / "steps.jsonl"
    )
    summary = result["summary"]
    assert summary["end_reasons"] == {"invalid_streak": 2}
    assert summary["invalid_moves"] == 64 and summary["same_board_same_action_repeats"] == 62
    assert summary["action_counts"]["left"] == summary["steps"]
    for episode in result["episodes"]:
        assert episode["longest_invalid_streak"] == 32
        assert episode["effective_moves"] + episode["invalid_moves"] == episode["length"]
    lines = (tmp_path / "steps.jsonl").read_text().splitlines()
    assert len(lines) == summary["steps"]
    assert all(json.loads(line)["action"] == 3 for line in lines)
    with pytest.raises(FileExistsError):
        rollout(ConstantPolicy(), TrainConfig(), [10000], trace_path=tmp_path / "steps.jsonl")


def test_legal_random_and_masked_greedy_never_choose_invalid_actions():
    for policy, mode in ((None, "legal_random"), (ConstantPolicy(), "masked")):
        result = rollout(policy, TrainConfig(), [10000, 10001, 10002], mode=mode)
        assert result["summary"]["invalid_moves"] == 0
        assert result["summary"]["end_reasons"].get("invalid_streak", 0) == 0


def test_bounded_training_saves_validation_selected_model_and_retains_logs(tmp_path):
    cfg = config()
    output = tmp_path / "training"
    result = train_masked(cfg, output)
    assert result["steps"] == 64 and result["updates"] > 0
    loaded = load_selected(output / "best.json")
    assert loaded.best_score == result["best_score"]
    records = [json.loads(line) for line in (output / "validation.jsonl").read_text().splitlines()]
    assert all(record["seeds"] == list(cfg.validation_seeds) for record in records)
    assert all(record["summary"]["invalid_moves"] == 0 for record in records)
    with pytest.raises(FileExistsError):
        train_masked(cfg, output)


@pytest.mark.parametrize("failure", ["budget", "gate"])
def test_experiment_cli_blocks_learning_before_passing_gate_and_within_budget(tmp_path, failure):
    plan = json.loads(Path("configs/phase11-plan.json").read_text())
    if failure == "budget":
        plan["steps_per_seed"] = 40000
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "gate.json").write_text(json.dumps({"passed": False}))
    result = subprocess.run(
        [
            sys.executable,
            "scripts/experiment_phase11.py",
            "train",
            "--root",
            str(tmp_path),
            "--plan",
            str(tmp_path / "plan.json"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    expected = "budget exceeds" if failure == "budget" else "passing pilot"
    assert expected in result.stderr
    assert not list(tmp_path.glob("seed-*"))


def test_masked_training_retains_failure_evidence(tmp_path, monkeypatch):
    from learning_2048_phase11.agent import MaskedDQN

    def fail(*args, **kwargs):
        raise RuntimeError("injected test failure")

    monkeypatch.setattr(MaskedDQN, "observe", fail)
    with pytest.raises(RuntimeError, match="injected"):
        train_masked(config(), tmp_path / "failed")
    events = [
        json.loads(line) for line in (tmp_path / "failed/events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["event"] == "failed" and "injected test failure" in events[-1]["traceback"]
    assert (tmp_path / "failed/config.json").exists()
