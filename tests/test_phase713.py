"""Phase 7.13 branch, measurement and pairing regression tests."""

import numpy as np

from learning_2048.afterstate.search import action_values, choose
from learning_2048.afterstate.training import Learner, Replay
from learning_2048_phase6.kernel import candidates
from scripts.analyze_phase713 import contrast
from scripts.phase713_learning import BehaviorLearner, MeasuredReplay
from scripts.phase713_run import project, spec_for
from scripts.phase713_view import html, javascript


def test_behavior_switch_leaves_epsilon_and_td_inherited():
    plan = {"capacity": 4, "learning_rate": 0.001, "epsilon": 1}
    pair = {"pair": "test", "initialization_seed": 0, "exploration_seed": 1, "sampling_seed": 2}
    a, b = [BehaviorLearner(spec_for(pair, d), plan) for d in (1, 2)]
    assert a.initial == b.initial and a.observe.__func__ is Learner.observe
    board = np.array([2, 2, 1, 0] + [0] * 12, np.int8)
    choices = candidates(board)
    assert [a.act(choices) for _ in range(20)] == [b.act(choices) for _ in range(20)]
    assert a.exploration.bit_generator.state == b.exploration.bit_generator.state
    b.plan = dict(plan, epsilon=0)
    q, mask, _, _ = action_values(board, b.parameters, 2)
    assert b.act(choices) == choose(q, mask)


def test_measurement_does_not_change_sample_or_rng_and_uses_afterstate():
    reference, measured = Replay(5), MeasuredReplay(5)
    for rank in (1, 8, 9, 10, 11):
        after = np.repeat(np.int8(rank), 16)
        for ring in (reference, measured):
            ring.append(after, np.repeat(np.int8(12), 16))
    a, b = [np.random.default_rng(22) for _ in range(2)]
    assert np.array_equal(reference.sample(a, 5), measured.sample(b, 5))
    assert a.bit_generator.state == b.bit_generator.state
    assert measured.counters() == {"sampled": 5, "high": 2, "top": 1}


def test_pairing_bootstrap_and_projection_guard():
    inputs = [([10, 30], [15, 35]), ([8, 9], [13, 14]), ([2, 1], [7, 6])]
    result = contrast({"bootstrap_seed": 1, "bootstrap_draws": 100}, inputs, 2)
    assert result["paired_shared_seed"]["interval_95"] == [5, 5]
    assert result["independent_three_pairs_t95"] == [5, 5]
    plan = {
        "limits": {"train_soft": 1360, "evaluation_soft": 1750, "artifact_soft": 1900000000},
        "projection": {
            "training_floor_moves": {"1": 265, "2": 640},
            "eval_floor_moves": 650,
            "length_margin": 1.35,
            "timing_margin": 1.15,
            "reserve_seconds": 130,
            "train_ceiling_seconds": 1210,
            "eval_ceiling_seconds": 340,
            "disk_margin": 1.5,
            "extra_bytes": 160000000,
        },
    }
    row = {"games": 40, "steps": 16000, "seconds": 10, "bytes": 100000}
    assert not project(plan, {"1": row, "2": row}, {"1": row}, 75)["passed"]


def test_replay_adapter_uses_shared_renderer_and_explicit_depths():
    page, app = html().decode(), javascript().decode()
    assert "/training" in page and "Phase 7.13" in page
    assert "phase713-depth1-a" in app and "phase713-depth2-a" in app
    assert "games[i < 6 ? 0 : 6].seed" in app
