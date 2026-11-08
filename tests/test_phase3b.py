import json
from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase3a.experiment import save_record, weight_hash
from learning_2048_phase3a.model import load_extended
from learning_2048_phase3b.diagnostics import diagnose
from learning_2048_phase3b.experiment import segment, train
from learning_2048_phase3b.protocol import NEW_SEEDS, OLD_SEEDS, validate
from learning_2048_phase3b.statistics import decision, paired, precision_estimate, t95_critical
from learning_2048_phase14.model import Config, NTuple
from learning_2048_phase14.protocol import sha, write_json


def plan():
    return json.loads(Path("configs/phase3b-plan.json").read_text())


def test_new_seed_game_ranges_do_not_overlap_old_or_validation():
    p = validate(plan())
    for a in p["new_training_seeds"]:
        assert Config(seed=a).alpha == 0.1
        for b in OLD_SEEDS:
            assert a + 99999 < b or b + 99999 < a
        assert a > p["validation_seeds"][1]
    assert len(set(NEW_SEEDS)) == 5


@pytest.mark.parametrize(
    "change",
    [
        {"new_training_seeds": list(OLD_SEEDS)},
        {"alpha": 0.05},
        {"symmetry": True},
        {"validation_seeds": [82000, 82099]},
        {"checkpoints": [50000, 150000]},
        {"maximum_learning_executions": 500010},
        {"practical_improvement": 0.01},
        {"decision_rule": "choose after seeing results"},
        {"memory_mib": 10000},
    ],
)
def test_protocol_rejects_posthoc_changes_and_budget_expansion(change):
    p = plan()
    p.update(change)
    with pytest.raises(ValueError):
        validate(p)


def test_student_critical_values_match_known_df4_df9():
    assert t95_critical(4) == pytest.approx(2.776445105, rel=1e-8)
    assert t95_critical(9) == pytest.approx(2.262157163, rel=1e-8)
    with pytest.raises(ValueError):
        t95_critical(199)


def test_saved_five_seed_result_and_ten_seed_uncertainty_use_rows():
    stored = json.loads(Path("artifacts/phase3a/paired-differences.json").read_text())["100000"][
        "won"
    ]
    diff = np.asarray(stored["paired_differences"])
    old = paired(diff, np.zeros_like(diff), resamples=100)
    assert old["seed_t_ci95"] == pytest.approx(stored["learning_seed_t_ci95_df4"])
    ten = np.tile(diff, (2, 1))
    result = paired(ten, np.zeros_like(ten), resamples=100)
    assert result["learning_seed_count"] == 10 and result["degrees_of_freedom"] == 9
    assert result["mean_difference"] == pytest.approx(-0.019)
    assert len(result["per_learning_seed"]) == 10
    assert (
        result["seed_t_ci95"][1] - result["seed_t_ci95"][0]
        < old["seed_t_ci95"][1] - old["seed_t_ci95"][0]
    )
    with pytest.raises(ValueError):
        paired(ten.T, np.zeros_like(ten.T), resamples=100)


@pytest.mark.parametrize(
    "seed_ci,cross_ci,expected",
    [
        ([0.051, 0.12], [0.06, 0.13], "A"),
        ([-0.02, 0.04], [-0.04, 0.049], "B"),
        ([-0.01, 0.07], [-0.02, 0.08], "C"),
        ([-0.01, 0.04], [-0.02, 0.08], "C"),
    ],
)
def test_practical_five_point_decision_is_fixed(seed_ci, cross_ci, expected):
    assert (
        decision({"seed_t_ci95": seed_ci, "crossed_seed_game_bootstrap_ci95": cross_ci}) == expected
    )


def episode(tile, won=False, first=None):
    result = {"max_tile": tile, "won": won, "truncated": False, "length": 100}
    if first is not None:
        result["first_1024_step"] = first
    return result


def test_failure_and_conditional_success_diagnosis_never_fills_missing_timing():
    result = diagnose([episode(512), episode(1024), episode(2048, True)])
    assert result["failed_max_tile_counts"] == {"1024": 1, "512": 1}
    assert result["reached_1024"] == 2 and result["win_rate_given_1024"] == 0.5
    assert result["remaining_steps_coverage"] == 0
    assert result["mean_remaining_steps_after_1024"] is None
    assert result["reached_games_missing_first_hit"] == 2


def test_known_timing_is_summarized_only_for_covered_episodes():
    result = diagnose([episode(1024, first=75), episode(2048, True)])
    assert result["mean_remaining_steps_after_1024"] == 25
    assert (
        result["remaining_steps_coverage"] == 1 and result["reached_games_missing_first_hit"] == 1
    )
    with pytest.raises(ValueError):
        diagnose([episode(1024, first=200)])


def test_precision_planning_keeps_common_game_uncertainty_separate():
    common = np.tile(np.linspace(-1, 1, 200), (10, 1))
    result = precision_estimate(common)
    assert result["total_seeds_at_current_game_count"] is None
    assert result["shared_game_variance"] > 0
    assert result["total_games_at_current_seed_count"] > 200
    with pytest.raises(ValueError):
        precision_estimate(np.zeros((1, 200)))


def test_new_seed_save_and_restore_reuse_unchanged_model_methods(tmp_path):
    model = NTuple(Config(seed=NEW_SEEDS[0]))
    model.games = model.steps = model.updates = 50000
    model.weights[1, 2] = 3.25
    path = tmp_path / "game-050000.npz"
    save_record(model, path, parent_sha256="zero")
    restored = load_extended(path)
    assert restored.episode.__func__ is NTuple.episode
    assert restored.config == model.config and weight_hash(restored) == weight_hash(model)
    assert restored.games == 50000 and not (tmp_path / "game-100000.npz").exists()


def test_smoke_segment_is_counted_once_and_failure_is_preserved(tmp_path, monkeypatch):
    model = NTuple(Config(seed=NEW_SEEDS[0]))

    def simulated(self, seed, **_):
        assert seed == self.config.seed + self.games
        self.games += 1
        self.steps += 1
        self.updates += 1
        self.weights[0, 0] = self.games
        return {"length": 1, "actions": [0], "seed": seed}

    monkeypatch.setattr(NTuple, "episode", simulated)
    segment(model, tmp_path, 10, plan(), evaluation=False)
    assert load_extended(tmp_path / "game-000010.npz").games == 10
    record = json.loads((tmp_path / "segment-000000-000010.json").read_text())
    assert record["games"] == 10
    with pytest.raises(FileExistsError):
        segment(NTuple(Config(seed=NEW_SEEDS[0])), tmp_path, 10, plan(), evaluation=False)
    write_json(tmp_path / "smoke-gate.json", {"passed": True, "counted_learning_games": 10})
    folder = tmp_path / "seed-partial"
    folder.mkdir()
    (folder / "episodes-aborted.jsonl").write_text('{"event":"aborted"}\n')
    with pytest.raises(ValueError, match="Partial/failed"):
        train(tmp_path, plan())


def test_completed_runs_are_not_retrained_or_overwritten(tmp_path, monkeypatch):
    seed = NEW_SEEDS[0]
    folder = tmp_path / f"seed-{seed}"
    folder.mkdir()
    model = NTuple(Config(seed=seed))
    model.games = model.steps = model.updates = 10
    save_record(model, folder / "game-000010.npz", parent_sha256="zero")
    write_json(
        tmp_path / "smoke-gate.json",
        {
            "passed": True,
            "counted_learning_games": 10,
            "seed": seed,
            "weight_sha256": weight_hash(model),
        },
    )
    for end in (50000, 100000):
        model.games = model.steps = model.updates = end
        save_record(model, folder / f"game-{end:06d}.npz", parent_sha256="saved")
        start = 10 if end == 50000 else 50000
        log = folder / f"episodes-{end}.jsonl"
        log.write_text("")
        write_json(
            folder / f"segment-{start:06d}-{end:06d}.json", {"log": str(log), "games": end - start}
        )
    before = {p.name: sha(p) for p in folder.iterdir()}
    p = plan()
    p["new_training_seeds"] = [seed]

    def forbid(*_, **__):
        raise AssertionError("Completed runs must not be retrained")

    monkeypatch.setattr("learning_2048_phase3b.experiment.segment", forbid)
    train(tmp_path, p)
    assert before == {p.name: sha(p) for p in folder.iterdir()}


def test_analysis_reads_old_saved_outcomes_without_loading_or_evaluating_old_models(
    tmp_path, monkeypatch
):
    import importlib.util

    spec = importlib.util.spec_from_file_location("analysis3b", "scripts/analyze_phase3b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root, old_root = tmp_path / "new", tmp_path / "old"
    episodes = [
        {"seed": s, "score": 1000, "won": False, "max_tile": 512, "length": 100, "truncated": False}
        for s in range(81000, 81200)
    ]
    for seed in OLD_SEEDS + NEW_SEEDS:
        folder = (old_root if seed in OLD_SEEDS else root) / f"seed-{seed}"
        folder.mkdir(parents=True)
        model = NTuple(Config(seed=seed))
        parent = "initial-zero"
        for games in (50000, 100000):
            model.games = model.steps = model.updates = games
            path = folder / f"game-{games:06d}.npz"
            record = save_record(model, path, parent_sha256=parent, episodes=episodes)
            parent = record["model_sha256"]
    original = module.load_extended

    def load_only_new(path):
        assert not path.is_relative_to(old_root)
        return original(path)

    def no_rollout(*_, **__):
        raise AssertionError("Analysis must use saved evaluation results")

    monkeypatch.setattr(module, "load_extended", load_only_new)
    monkeypatch.setattr(NTuple, "episode", no_rollout)
    p = plan()
    p["old_root"] = str(old_root)
    result = module.records(root, p)
    assert len(result) == 10 and len(result[OLD_SEEDS[0]][50000]["episodes"]) == 200
    path = root / f"seed-{NEW_SEEDS[0]}/checkpoint-050000.json"
    record = json.loads(path.read_text())
    record["episodes"][0]["seed"] = 82000
    path.write_text(json.dumps(record))
    with pytest.raises(AssertionError, match="validation"):
        module.records(root, p)
