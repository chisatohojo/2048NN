import json

import numpy as np
import pytest

from learning_2048_phase3f.experience import frozen_game
from learning_2048_phase3f.experiment import SEEDS, pair_check, teachers_for
from learning_2048_phase3f.model import Config, FixedTuple
from learning_2048_phase3g.experience import add, diagnostic, empty_diagnostic, game
from learning_2048_phase3g.experiment import train_seed
from learning_2048_phase3g.protocol import COMPARISONS, plan
from learning_2048_phase3g.statistics import summarize
from scripts.analyze_phase3g import contrasts


@pytest.fixture(scope="module")
def teachers():
    return teachers_for(SEEDS[0])


@pytest.mark.parametrize("mix,teacher", [("p0", "A0"), ("p1", "B1")])
@pytest.mark.parametrize("offset", [0, 1, 2])
def test_endpoint_experience_matches_teacher_and_phase3f_stream(teachers, mix, teacher, offset):
    seed = SEEDS[0] + offset
    e = game(teachers, mix, seed)
    legacy = teachers[teacher].episode(seed)
    assert e.teacher == teacher
    assert e.actions[: e.length].tolist() == legacy["actions"]
    assert e.record()["score"] == legacy["score"]
    assert e.won == legacy["won"] and e.length == legacy["length"]
    assert not any(
        a.flags.writeable for a in (e.states, e.afters, e.actions, e.gains, e.first_wins)
    )


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
def test_midpoint_replays_phase3f_exactly_without_updates(teachers, offset):
    seed = SEEDS[0] + offset
    a = game(teachers, "p05", seed)
    b = frozen_game(teachers, seed)
    assert a.payload() == b.payload() and a.digest() == b.digest()


def test_same_game_and_teacher_give_identical_experience_across_mixtures(teachers):
    seen = set()
    for offset in range(100):
        seed = SEEDS[0] + offset
        mixed = game(teachers, "p05", seed)
        mix = "p0" if mixed.teacher == "A0" else "p1"
        endpoint = game(teachers, mix, seed)
        assert endpoint.payload() == mixed.payload()
        seen.add(mixed.teacher)
        if len(seen) == 2:
            break
    assert seen == {"A0", "B1"}


def test_visited_state_occupancy_and_per_game_max_diagnostics(teachers):
    e = game(teachers, "p0", SEEDS[0], max_steps=4)
    d = diagnostic(e)
    expected = np.bincount((e.states[: e.length] == 0).sum(axis=1), minlength=17)
    assert d["empty_cells_hist"] == expected.tolist()
    assert sum(d["empty_cells_hist"]) == e.length
    assert d["max_tile_hist"] == {str(1 << int(e.states[e.length].max())): 1}
    assert d["bonus_events"] == int(e.won)
    aggregate = empty_diagnostic()
    add(aggregate, d)
    add(aggregate, d)
    assert aggregate["games"] == 2 and aggregate["steps"] == 2 * e.length
    assert aggregate["empty_cells_hist"] == [2 * n for n in d["empty_cells_hist"]]


def test_resume_reuses_exact_phase3f_updates_and_common_input(tmp_path, teachers):
    models = train_seed(tmp_path, "p0", SEEDS[0], target=2)
    assert models["U"].games == 2
    resumed = train_seed(tmp_path, "p0", SEEDS[0], target=4, resume=2)
    reference = {n: FixedTuple(Config(SEEDS[0], b)) for n, b in (("U", 0), ("B", 4096))}
    for index in range(4):
        e = game(teachers, "p0", SEEDS[0] + index)
        for m in reference.values():
            m.ingest(e)
    pair_check(resumed)
    for n in ("U", "B"):
        assert resumed[n].state() == reference[n].state()
        np.testing.assert_array_equal(resumed[n].weights, reference[n].weights)
    with pytest.raises(FileExistsError):
        train_seed(tmp_path, "p0", SEEDS[0], target=4, resume=2)


def test_two_endpoint_interactions_and_eight_comparisons():
    rng = np.random.default_rng(12)
    mats = {
        m: {c: rng.integers(0, 2, (10, 500)) for c in ("U0", "U1", "B0", "B1")}
        for m in ("p0", "p05", "p1")
    }
    d = contrasts(mats)
    assert tuple(d) == COMPARISONS
    for b in (0, 1):
        np.testing.assert_array_equal(
            d[f"interaction_infer{4096 * b}_p1_minus_p0"],
            (mats["p1"][f"B{b}"] - mats["p1"][f"U{b}"])
            - (mats["p0"][f"B{b}"] - mats["p0"][f"U{b}"]),
        )
    r = summarize(d["p0_B0_minus_U0"], resamples=1000)
    assert r["independent_learning_seeds"] == 10 and r["degrees_of_freedom"] == 9
    for method in ("seed_t", "game_only_bootstrap", "crossed_bootstrap"):
        a = r["intervals"]["bonferroni99_375"][method]
        n = r["intervals"]["nominal95"][method]
        assert a[0] <= n[0] <= n[1] <= a[1]


def test_plan_keeps_independent_evaluation_and_protected_legacy(teachers):
    p = plan()
    assert p["validation_seeds"] == [94000, 94499]
    assert p["final_sets_used"] is False and p["model_selection"] is False
    assert p["maximum_new_shared_training_games"] == 1000000
    with pytest.raises(ValueError):
        game(teachers, "unknown", SEEDS[0])
    with pytest.raises(ValueError):
        summarize(np.zeros((500, 10)), resamples=100)
    assert json.loads(json.dumps(p))["teacher_B1_probabilities"] == {
        "p0": 0.0,
        "p05": 0.5,
        "p1": 1.0,
    }
