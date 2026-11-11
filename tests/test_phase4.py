import ast
import inspect
import json

import numpy as np
import pytest

from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3f.model import Config, FixedTuple
from learning_2048_phase4 import inference
from learning_2048_phase4.protocol import BONUSES, FINAL_SEEDS, load, path_for
from learning_2048_phase4.statistics import contrast


@pytest.mark.parametrize("bonus", [0, 4096])
@pytest.mark.parametrize("seed", [91900, 91901, 91902])
def test_instrumented_kernel_matches_legacy_actions_and_outcome(bonus, seed):
    model = FixedTuple(Config(2300000000, bonus))
    rng = np.random.default_rng(71)
    model.weights[:] = rng.normal(0, 3, model.weights.shape).astype(np.float32)
    before = model.weights.tobytes()
    policy = InferencePolicy.from_model(model, inference_bonus=bonus)
    got = inference.episode(policy, seed)
    reference = policy.episode(seed)
    for key in (
        "seed",
        "score",
        "max_tile",
        "length",
        "terminated",
        "won",
        "truncated",
        "game_over",
        "first_1024_step",
        "actions",
    ):
        assert got[key] == reference[key]
    assert got["invalid_actions"] == 0 and model.weights.tobytes() == before
    assert not policy.weights.flags.writeable


def test_kernel_cannot_update_and_illegal_actions_are_checked():
    tree = ast.parse(inspect.getsource(inference.play.py_func))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"update", "train", "save", "td_target"} & names
    assert "learning" not in inspect.signature(inference.play.py_func).parameters
    assert "alpha" not in inspect.signature(inference.play.py_func).parameters
    assert "Illegal action selected" in inspect.getsource(inference.play.py_func)


def test_every_registered_model_exists_and_has_expected_configuration():
    for condition, bonus in BONUSES.items():
        for index in range(10):
            assert path_for(condition, index).is_file()
            model = load(condition, index)
            assert model.games == 50000 and model.config.max_steps == 2000
            assert getattr(model.config, "bonus", 0) == (0 if condition == "A" else 4096)
            assert (
                InferencePolicy.from_model(model, inference_bonus=bonus).identity()[
                    "inference_bonus"
                ]
                == bonus
            )


def test_final_seeds_are_distinct_and_separate_from_known_domains():
    assert len(FINAL_SEEDS) == 1000 and FINAL_SEEDS[0] == 5000000 and FINAL_SEEDS[-1] == 5000999
    assert len(set(FINAL_SEEDS)) == 1000
    assert max(FINAL_SEEDS) < 10000000 and min(FINAL_SEEDS) > 1095000


def test_two_level_paired_statistics_and_multiplicity():
    rng = np.random.default_rng(8)
    d = rng.integers(-1, 2, (10, 1000))
    result = contrast(d, resamples=500)
    assert result["mean_difference"] == pytest.approx(d.mean())
    assert result["independent_learning_pairs"] == 10
    for method in ("seed_t", "game_only_bootstrap", "crossed_bootstrap"):
        a = result["intervals"]["nominal95"][method]
        b = result["intervals"]["bonferroni97_5"][method]
        assert b[0] <= a[0] <= a[1] <= b[1]
    with pytest.raises(ValueError):
        contrast(np.zeros((1000, 10)), resamples=100)


def test_one_shot_failure_preserves_marker_and_refuses_second_attempt(tmp_path, monkeypatch):
    from scripts import experiment_phase4 as runner

    root = tmp_path / "runs" / "phase4-final"
    monkeypatch.setattr(runner, "Path", lambda _: root)
    monkeypatch.setattr(runner, "verify_committed", lambda: "fixed-commit")
    monkeypatch.setattr(runner, "verify", lambda: {"models": {}})
    monkeypatch.setattr(runner, "sha", lambda _: "fixed-sha")

    def fail(*args):
        raise RuntimeError("synthetic missing model")

    monkeypatch.setattr(runner, "load", fail)
    with pytest.raises(RuntimeError, match="synthetic missing model"):
        runner.run()
    started = (root / "started.json").read_bytes()
    failure = (root / "failure.json").read_bytes()
    assert json.loads(failure)["retry_permitted"] is False
    with pytest.raises(FileExistsError):
        runner.run()
    assert (root / "started.json").read_bytes() == started and (
        root / "failure.json"
    ).read_bytes() == failure
    assert not list(root.glob("*.jsonl"))


def test_synthetic_saved_logs_are_aggregated_and_verified_without_running_games(
    tmp_path, monkeypatch
):
    from scripts import analyze_phase4, verify_phase4

    root = tmp_path / "runs" / "phase4-final"
    root.mkdir(parents=True)
    (root / "started.json").write_text(json.dumps({"preregistration_commit": "synthetic"}))
    (root / "completed.json").write_text(
        json.dumps(
            {"conditions": 3, "models": 30, "games": 30000, "exceptions": 0, "one_shot": True}
        )
    )
    models = {}
    for c, threshold in (("A", 2), ("B", 5), ("C", 6)):
        for i in range(10):
            info = {"model": c, "index": i}
            models[f"{c}/{i}"] = info
            path = root / f"{c}-{i:02d}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for seed in range(1000):
                    won = (seed + i) % 10 < threshold
                    e = {
                        "seed": seed,
                        "score": 100 + seed,
                        "max_tile": 2048 if won else 1024,
                        "length": 1,
                        "won": won,
                        "game_over": not won,
                        "truncated": False,
                        "invalid_actions": 0,
                        "action_counts": [1, 0, 0, 0],
                    }
                    f.write(json.dumps(e) + "\n")
            meta = {
                "condition": c,
                "index": i,
                "games": 1000,
                "source": info,
                "raw_sha256": analyze_phase4.sha(path),
                "seconds": 1.0,
                "peak_rss_bytes": 1,
            }
            (root / f"{c}-{i:02d}.json").write_text(json.dumps(meta))
    registration = {"models": models, "legacy": {}}
    monkeypatch.setattr(analyze_phase4, "Path", lambda p: tmp_path / p)
    monkeypatch.setattr(analyze_phase4, "FINAL_SEEDS", tuple(range(1000)))
    monkeypatch.setattr(analyze_phase4, "verify", lambda: registration)
    monkeypatch.setattr(analyze_phase4, "contrast", lambda d: contrast(d, resamples=100))
    analyze_phase4.analyze()
    monkeypatch.setattr(verify_phase4, "Path", lambda p: tmp_path / p)
    monkeypatch.setattr(verify_phase4, "verify", lambda: registration)
    monkeypatch.setattr(verify_phase4, "contrast", lambda d: contrast(d, resamples=100))
    verify_phase4.main()
    result = json.loads((tmp_path / "artifacts/phase4/verification.json").read_text())
    assert result["saved_final_games_verified"] == 30000 and result["final_game_executions"] == 0
