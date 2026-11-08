import ast
import hashlib
import inspect
import json
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase3d.model import BonusTuple, Config, load_policy, rollout
from learning_2048_phase3d.reward import transition
from learning_2048_phase3e import inference
from learning_2048_phase3e.experiment import COEFFICIENTS, legacy_inventory, model_path, validate
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3e.statistics import differences, summarize
from learning_2048_phase14.model import NTuple


@pytest.mark.parametrize("group,bonus", [("A", 0), ("A", 4096), ("B", 0), ("B", 4096)])
def test_saved_weights_only_inference_matches_legacy_full_trajectory(group, bonus):
    model = load_policy(model_path(group, 1300000000))
    before = (
        model.weights.tobytes(),
        asdict(model.config),
        json.dumps(
            {k: v for k, v in model.__dict__.items() if k not in ("weights", "config")},
            sort_keys=True,
        ),
    )
    policy = InferencePolicy.from_model(model, inference_bonus=bonus)
    for seed in (91900, 91901):
        assert policy.episode(seed) == rollout(
            model, seed, bonus=bonus, learning=False, diagnostics=True
        )
    assert model.weights.tobytes() == before[0]
    assert asdict(model.config) == before[1]
    assert policy.training_state_json == before[2]
    assert policy.weights.tobytes() == before[0]
    assert not policy.weights.flags.writeable
    assert policy.identity()["training_config"] == before[1]
    with pytest.raises(ValueError):
        policy.weights[0, 0] = 1
    with pytest.raises(FrozenInstanceError):
        policy.inference_bonus = 17
    with pytest.raises(TypeError):
        policy.episode(91900, learning=True)


@pytest.mark.parametrize("bonus", [0, 4096])
def test_bonus_affects_only_legal_first_crossing_and_original_score_separate(bonus):
    model = BonusTuple(Config(bonus=4096))
    policy = InferencePolicy.from_model(model, inference_bonus=bonus)
    board = [1024, 1024, 2, 0] + [0] * 12
    q = policy.action_values(board)
    assert np.max(q) == 2048 + bonus
    reward, extra, paid = transition(2048, 10, 11, True, False, bonus)
    assert reward == 2048 + bonus and extra == bonus and paid
    assert transition(4096, 11, 12, True, paid, bonus)[:2] == (4096, 0)
    assert transition(2048, 10, 11, False, False, bonus)[1] == 0
    model.weights.fill(1000)
    high = InferencePolicy.from_model(model, inference_bonus=4096)
    assert np.max(high.action_values(board)) == 17000  # finite reward, no forced winning rule


def test_inference_kernel_has_no_learning_calls_and_no_alpha_or_update_flag():
    tree = ast.parse(inspect.getsource(inference.play.py_func))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"update", "td_target", "save", "train"} & names
    assert "learning" not in inspect.signature(inference.play.py_func).parameters
    assert "alpha" not in inspect.signature(inference.play.py_func).parameters
    assert not hasattr(InferencePolicy, "save")
    assert not hasattr(InferencePolicy, "train")


@pytest.mark.parametrize("bonus", [-1, 1, 8192, True])
def test_unregistered_inference_bonus_rejected(bonus):
    with pytest.raises(ValueError):
        InferencePolicy.from_model(NTuple(), inference_bonus=bonus)


@pytest.mark.parametrize(
    "change",
    [
        {"validation_seeds": [82000, 82499]},
        {"learning_executions": 1},
        {"primary_family_size": 1},
        {"conditions": {"A0": ["A", 0]}},
    ],
)
def test_plan_rejects_new_training_final_set_or_posthoc_conditions(change):
    p = json.loads(Path("configs/phase3e-plan.json").read_text())
    validate(p)
    p.update(change)
    with pytest.raises(ValueError):
        validate(p)


def test_factorial_four_contrasts_and_exact_total_decomposition():
    rng = np.random.default_rng(31)
    m = {c: rng.integers(2, size=(10, 500)) for c in ("A0", "A1", "B0", "B1")}
    d = differences(m, COEFFICIENTS)
    np.testing.assert_array_equal(d["4_interaction"], (m["B1"] - m["B0"]) - (m["A1"] - m["A0"]))
    np.testing.assert_array_equal(
        m["B1"] - m["A0"], d["1_A1_minus_A0"] + d["3_B0_minus_A0"] + d["4_interaction"]
    )
    result = summarize(d["4_interaction"], resamples=1000)
    assert result["independent_learning_seeds"] == 10 and result["degrees_of_freedom"] == 9
    assert result["mean_difference"] == pytest.approx(d["4_interaction"].mean())
    for method in ("seed_t", "game_only_bootstrap", "crossed_bootstrap"):
        n = result["intervals"]["nominal95"][method]
        a = result["intervals"]["bonferroni98_75"][method]
        assert a[0] <= n[0] <= n[1] <= a[1]
    with pytest.raises(ValueError):
        summarize(np.zeros((500, 10)), resamples=100)


def test_source_bonus_training_setting_is_not_rewritten_by_override():
    model = BonusTuple(Config(bonus=4096))
    policy = InferencePolicy.from_model(model, inference_bonus=0)
    assert policy.identity()["training_config"]["bonus"] == 4096
    assert model.config.bonus == 4096 and policy.inference_bonus == 0
    assert hashlib.sha256(policy.weights.tobytes()).hexdigest() == policy.source_weight_sha256


def test_final_data_protected_by_attributes_without_content_hash_read(tmp_path, monkeypatch):
    import learning_2048_phase3e.experiment as experiment

    monkeypatch.chdir(tmp_path)
    final = Path("artifacts/baselines/final.json")
    final.parent.mkdir(parents=True)
    final.write_text("do not read")
    model = Path("runs/phase3d-main/model.bin")
    model.parent.mkdir(parents=True)
    model.write_bytes(b"permitted model")
    original = experiment.sha

    def guarded(path):
        assert Path(path) != final
        return original(path)

    monkeypatch.setattr(experiment, "sha", guarded)
    manifest = legacy_inventory(Path("runs/phase3e"))
    assert "sha256" not in manifest[final.as_posix()]
    assert "sha256" in manifest[model.as_posix()]
    experiment.check_legacy(manifest)
