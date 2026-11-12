import json
from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase6.model import load_checkpoint as load_v1
from learning_2048_phase6.model import rollout as rollout_v1
from learning_2048_phase6.model import save_checkpoint as save_v1
from learning_2048_phase61.model import load_checkpoint as load_v2
from learning_2048_phase61.model import migrate
from learning_2048_phase61.model import rollout as rollout_v2
from learning_2048_phase61.model import save_checkpoint as save_v2
from learning_2048_phase62.kernel import episode
from learning_2048_phase62.states import validate_state, verify_resume


@pytest.fixture(scope="module")
def authentic():
    collection = Path("runs/phase62-collection/selected.json")
    if not collection.exists():
        pytest.skip("Authentic collected states unavailable")
    selected = json.loads(collection.read_text(encoding="utf-8"))["selected"]["0"]
    for item in selected:
        state = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
        if max(state["final_board"]) < 8192 and state["remaining_actions"]:
            return state
    raise AssertionError("No suitable authentic state")


@pytest.fixture(scope="module")
def source():
    p = Path("runs/phase61-main/model-0/A/checkpoint-003000.npz")
    if not p.exists():
        pytest.skip("Prior checkpoint unavailable")
    return load_v1(p)[0]


def test_authentic_restore_replays_every_original_action(authentic, source):
    assert validate_state(authentic)
    assert verify_resume(authentic, source, authentic["remaining_actions"])
    result = episode(
        source,
        17_000_000_000_000,
        version=1,
        initial_state=authentic,
        max_steps=len(authentic["remaining_actions"]),
    )
    assert result["actions"] == authentic["remaining_actions"]
    assert result["final_board"] == authentic["final_board"]
    assert result["final_score"] == authentic["final_score"]
    assert result["bonus2048"] == 0 and result["bonus4096"] == 0


@pytest.mark.parametrize("version", [1, 2])
def test_normal_training_identical_to_existing_td(source, version):
    original_weights = source.copy() if version == 1 else migrate(source)
    new_weights = original_weights.copy()
    old_fn = rollout_v1 if version == 1 else rollout_v2
    seed = 17_000_000_001_000 + version
    old = old_fn(original_weights, seed, goal=8192, max_steps=4000, learning=True)
    new = episode(new_weights, seed, version=version, max_steps=4000, learning=True)
    assert new["actions"] == old["actions"]
    assert new["score_gained"] == old["score"] and new["steps"] == old["steps"]
    assert new["bonus2048"] == old["bonus2048"]
    assert np.array_equal(original_weights, new_weights)
    assert new["updates"] == new["steps"]
    assert 0 <= new["effective_updates"] <= new["updates"]


def test_migration_and_high_tile_updates(authentic, source):
    migrated = migrate(source)
    a = episode(source, 17_000_000_002_000, version=1, initial_state=authentic, max_steps=100)
    b = episode(migrated, 17_000_000_002_000, version=2, initial_state=authentic, max_steps=100)
    assert a["actions"] == b["actions"] and a["final_board"] == b["final_board"]
    result = episode(
        migrated,
        17_000_000_002_000,
        version=2,
        initial_state=authentic,
        max_steps=100,
        learning=True,
    )
    assert result["board_visits"][0] == result["steps"]
    assert result["tuple_visits"][0] >= result["steps"]
    assert result["tuple_effective_updates"][0] > 0 and result["bonus2048"] == 0


@pytest.mark.parametrize("version", [1, 2])
def test_episode_boundary_checkpoint_restart(authentic, source, tmp_path, version):
    first = source.copy() if version == 1 else migrate(source)
    second = first.copy()
    load_fn, save_fn = (load_v1, save_v1) if version == 1 else (load_v2, save_v2)
    seed = 17_000_000_003_000
    for n in range(2):
        episode(
            first, seed + n, version=version, initial_state=authentic, max_steps=100, learning=True
        )
    episode(second, seed, version=version, initial_state=authentic, max_steps=100, learning=True)
    path = tmp_path / "state.npz"
    save_fn(path, second, {"games": 1, "next_seed": seed + 1})
    restored, info = load_fn(path)
    episode(
        restored,
        info["next_seed"],
        version=version,
        initial_state=authentic,
        max_steps=100,
        learning=True,
    )
    assert np.array_equal(first, restored)


def test_invalid_state_and_nan_stop(authentic, source):
    invalid = {**authentic, "reached2048": False}
    with pytest.raises(ValueError):
        episode(source, 1, version=1, initial_state=invalid, max_steps=1)
    bad = np.full_like(source, np.nan)
    with pytest.raises(FloatingPointError):
        episode(bad, 1, version=1, max_steps=1, learning=True)


@pytest.mark.parametrize(("rank", "threshold_index"), [(12, 1), (13, 2)])
def test_synthetic_high_tile_feature_update_counters(rank, threshold_index):
    from learning_2048_phase61 import kernel as v2
    from learning_2048_phase62.kernel import train_segment

    board = np.zeros(16, dtype=np.int8)
    board[:2] = rank
    weights = np.ones((17, 16**4), dtype=np.float32)
    result = train_segment(
        weights, board, np.array([[0.5, 0.5]]), np.array([0.5]), 2, True, True, 0.1, True
    )
    assert result[7][threshold_index] == 1  # board visits
    assert result[8][threshold_index] > 0  # tuple visits
    assert result[10][threshold_index] > 0  # changed tuple weights
    assert result[11] == 1  # TD event with actual weight changes
    distinct = []
    for tile_rank in (12, 13, 14):
        candidate = np.zeros(16, dtype=np.int8)
        candidate[0] = tile_rank
        distinct.append(int(v2.addresses(candidate)[0]))
    assert len(set(distinct)) == 3


def test_experiment_rejects_resource_limits_above_cap():
    import json
    from pathlib import Path

    from scripts.experiment_phase62 import validate_plan

    plan = json.loads(Path("configs/phase62-plan.json").read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    for key, value in (
        ("max_wall_seconds", 7201),
        ("max_rss_bytes", 1073741825),
        ("max_output_bytes", 2147483649),
        ("max_total_updates", 20000001),
        ("cpu_threads", 3),
    ):
        with pytest.raises(ValueError):
            validate_plan({**plan, key: value})
