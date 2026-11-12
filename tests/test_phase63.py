import copy
import json
from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase6.model import load_checkpoint
from learning_2048_phase61.model import load_checkpoint as load_v2
from learning_2048_phase61.model import migrate
from learning_2048_phase61.model import save_checkpoint as save_v2
from learning_2048_phase62.kernel import episode
from learning_2048_phase62.states import verify_resume
from learning_2048_phase63.branch import branch_state, choose_start


@pytest.fixture(scope="module")
def authentic():
    p = Path("runs/phase62-collection/selected.json")
    if not p.exists():
        pytest.skip("Collected states unavailable")
    path = json.loads(p.read_text(encoding="utf-8"))["selected"]["0"][0]["path"]
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_branch_is_seeded_independent_and_preserves_achievement(authentic):
    prior = copy.deepcopy(authentic)
    x = branch_state(authentic, 41000000000000)
    y = branch_state(authentic, 41000000000001)
    assert authentic == prior
    assert x == branch_state(authentic, 41000000000000)
    assert x["environment_rng_state"] != y["environment_rng_state"]
    assert x["tie_rng_state"] != y["tie_rng_state"]
    assert x["board"] == y["board"] == authentic["board"]
    assert x["reached2048"] and x["reached4096"]
    for bad in (-1, 1.5):
        with pytest.raises(ValueError):
            branch_state(authentic, bad)


def test_original_replay_and_no_bonus_on_branch(authentic):
    p = Path("runs/phase61-main/model-0/A/checkpoint-003000.npz")
    if not p.exists():
        pytest.skip("Prior checkpoint unavailable")
    w, _ = load_checkpoint(p)
    assert verify_resume(authentic, w, authentic["remaining_actions"])
    branched = branch_state(authentic, 41000000000000)
    model = migrate(w)
    result = episode(model, 1, version=2, initial_state=branched, max_steps=100, learning=True)
    assert result["bonus2048"] == result["bonus4096"] == 0
    assert result["updates"] == result["steps"]
    assert all(np.isfinite(model.ravel()))


def test_start_decisions_reproducible_and_probabilities():
    for p in (0, 0.1, 0.25):
        values = [choose_start(40000000000000 + i, p, 16) for i in range(5000)]
        assert values == [choose_start(40000000000000 + i, p, 16) for i in range(5000)]
        assert abs(sum(x is not None for x in values) / len(values) - p) < 0.03


def test_fixed_seed_domains_and_train_diagnostic_state_split():
    plan = json.loads(Path("configs/phase63-plan.json").read_text(encoding="utf-8"))
    start = plan["train_seed_start"]
    end = start + len(plan["model_indices"]) * plan["train_seed_stride"]
    assert end < plan["validation_seed_start"] < plan["report_seed_start"]
    assert not start <= 5_000_000 < end
    training = {i for i in range(20) if i % 5 != 0}
    diagnostic = {i for i in range(20) if i % 5 == 0}
    assert len(training) == 16 and len(diagnostic) == 4 and not training & diagnostic


def test_plan_limits_and_evaluation_guard(tmp_path, monkeypatch):
    from scripts import experiment_phase63 as experiment

    plan = json.loads(Path("configs/phase63-plan.json").read_text(encoding="utf-8"))
    experiment.validate_plan(plan)
    with pytest.raises(ValueError):
        experiment.validate_plan({**plan, "max_rss_bytes": 1073741825})
    with pytest.raises(ValueError):
        experiment.validate_plan({**plan, "report_seed_start": plan["train_seed_start"]})
    monkeypatch.setattr(
        experiment, "rollout_v2", lambda weights, seed, **kwargs: {"seed": seed, "actions": []}
    )
    monkeypatch.setattr(experiment, "metrics", lambda rows: {"count": len(rows)})
    checks = []
    result = experiment.evaluate(
        np.zeros((1,), dtype=np.float32), 2, 100, 100, None, tmp_path / "eval.jsonl",
        check=lambda: checks.append(True),
    )
    assert result["count"] == 100 and len(checks) == 2


def test_branch_checkpoint_resume_matches_uninterrupted(authentic, tmp_path):
    p = Path("runs/phase61-main/model-0/A/checkpoint-003000.npz")
    if not p.exists():
        pytest.skip("Prior checkpoint unavailable")
    old, _ = load_checkpoint(p)
    first = migrate(old)
    second = first.copy()
    seeds = (40_000_000_000_100, 40_000_000_000_101)
    for seed in seeds:
        episode(first, seed, version=2, initial_state=branch_state(authentic, seed),
                max_steps=100, learning=True)
    episode(second, seeds[0], version=2, initial_state=branch_state(authentic, seeds[0]),
            max_steps=100, learning=True)
    path = tmp_path / "checkpoint.npz"
    save_v2(path, second, {"next_seed": seeds[1]})
    second, metadata = load_v2(path)
    seed = metadata["next_seed"]
    episode(second, seed, version=2, initial_state=branch_state(authentic, seed),
            max_steps=100, learning=True)
    assert np.array_equal(first, second)


def test_branch_spawn_uses_legal_empty_cell_and_original_probabilities(authentic):
    from learning_2048_phase6.interactive import ranks
    from learning_2048_phase6.kernel import candidates
    from learning_2048_phase14.kernel import spawn

    boards, _, legal = candidates(ranks(authentic["board"]))
    board = boards[np.flatnonzero(legal)[0]]
    counts = {1: 0, 2: 0}
    for seed in range(2000):
        state = branch_state(authentic, 45_000_000_000_000 + seed)
        rng = np.random.default_rng()
        rng.bit_generator.state = state["environment_rng_state"]
        out = spawn(board, *rng.random(2))
        changed = np.flatnonzero(out != board)
        assert len(changed) == 1 and board[changed[0]] == 0
        counts[int(out[changed[0]])] += 1
    assert 0.87 < counts[1] / 2000 < 0.93
