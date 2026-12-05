from types import SimpleNamespace

import numpy as np
import pytest

from learning_2048.afterstate import local_value
from learning_2048.gen2.live_archive import pair
from scripts import phase717_learning as old
from scripts.phase720_config import PLAN, read, specs
from scripts.phase720_learning import Training, fixed_learner, replay_experience
from scripts.phase720_run import projection


def test_formal_technical_and_future_evaluation_streams_are_disjoint():
    plan = read(PLAN)
    formal = list(specs(plan))
    assert len(formal) == 3 and sum(len(s["game_seeds"]) for s in formal) == 9000
    assert plan["save_games"] == [0, 1000, 2000, 3000]
    values = [s["game_seeds"] for s in formal]
    values.append(next(specs(plan, technical=True))["game_seeds"])
    ev = plan["evaluation"]
    values.append(list(range(ev["seed_start"], ev["seed_start"] + 200)))
    flat = [s for row in values for s in row]
    assert len(flat) == len(set(flat)) and ev["total_evaluation_games"] == 2800
    for spec in formal:
        assert spec["game_seed_start"] == spec["game_seeds"][0]


def test_explicit_learner_selection_restores_old_default_on_error():
    previous = old.LEARNERS.copy()
    with pytest.raises(RuntimeError), fixed_learner():
        assert old.LEARNERS["local"].__name__ == "FastLocalLearner"
        raise RuntimeError("controlled")
    assert old.LEARNERS == previous


def test_fifo_high_tile_counts_include_both_roles_without_mutation():
    data = np.zeros((8, 2, 16), np.int8)
    data[:4, 0, 0] = [9, 10, 11, 12]
    data[:4, 1, 0] = [12, 11, 10, 9]
    data[4:] = 62
    learner = SimpleNamespace(replay=SimpleNamespace(data=data, size=4))
    before = data.tobytes()
    result = replay_experience(learner)
    assert result["size"] == 4
    assert result["afterstate"] == result["spawned"] == {"512": 4, "1024": 3, "2048": 2, "4096": 1}
    assert data.tobytes() == before


def test_milestone_preserves_legacy_model_bytes_and_rejects_overwrite(tmp_path):
    engine = object.__new__(Training)
    engine.root, engine.name, engine.identity = tmp_path, "test-local", "fixed-identity"
    engine.plan = {"save_games": [0, 1000, 2000, 3000]}
    raw = local_value.initialize(720001)
    stamp = {"cpu_ns": 123, "wall_ns": 456}
    engine.milestone(1000, raw, stamp, {"sha256": "checkpoint"})
    row = pair(tmp_path / "milestones", 1000, 0)
    import base64

    assert base64.b64decode(row["weights"]) == raw
    assert row["training_games"] == 1000 and row["cpu_ns"] == 123
    engine.milestone(1000, raw, stamp, {"sha256": "checkpoint"})
    with pytest.raises(RuntimeError):
        engine.milestone(1000, local_value.initialize(720002), stamp, {"sha256": "checkpoint"})


def test_training_projection_keeps_growth_reserves_and_never_discounts_short_run():
    plan = read(PLAN)
    history = read("artifacts/phase717/results.json")
    args = dict(
        technical_seconds=20,
        elapsed=1800,
        preflight=1600,
        peak=400_000_000,
        current_bytes=1_000_000,
    )
    a = projection(plan, history, 0.5, **args)
    b = projection(plan, history, 1.0, **args)
    assert a == b and a["training_ratio_used"] == 1
    assert a["training_seconds"] > 900 and a["research_forecast_seconds"] < 1750
    assert a["postflight_hash_seconds"] == 2240 and a["formal_training_games"] == 9000
    assert a["independent_evaluation_games"] == 0 and a["gradient_updates_approx"] > 100000
