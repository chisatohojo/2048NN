"""Regression checks for archived-board diagnosis without any rollout."""

from collections import Counter

import numpy as np

from learning_2048.afterstate.game import binary
from learning_2048_phase6.kernel import candidates
from scripts.analyze_phase712 import add_updates, update_range
from scripts.phase712_replay import Cohort, Coverage, Sample, features, legal_count, replay
from scripts.phase712_values import cluster_interval, gap, rankdata, tau_b


def archive_frame():
    return {
        "start": {"board": [2, 2] + [0] * 14},
        "moves_b64": binary(bytes([3 | (15 << 2)])),
        "finish": {"board": [4] + [0] * 14 + [2]},
        "step_count": 1,
        "max_tile": 4,
        "score": 4,
        "milestones": [{"step": 1, "tile": 4}],
        "end_reason": "step_cap",
    }


def test_saved_merge_stages_and_future_exclude_immediate_reward():
    restored = replay(archive_frame(), 1)
    pre, after, scores, _, natural = restored
    assert not natural and pre[0, :2].tolist() == [1, 1]
    assert after[0, 0] == 2 and after[0, 15] == 0 and pre[1, 15] == 1
    assert scores.tolist() == [0, 4]
    cohort = Cohort()
    rows, after_rows, codes = cohort.add(pre, after, scores, natural, 1)
    assert after_rows[0, 2] == 15 and cohort.stages["post"].empties[0, 14] == 1
    assert cohort.export()["recorded_random_actions"] == 1
    plan = {"sampling_seed": 7, "stratum_games": [1] * 5, "positions_per_game": [2] * 5}
    sample = Sample(plan)
    sample.add("test", 0, 4, restored, rows, after_rows)
    sample.add("test", 1, 5, restored, rows, after_rows)
    assert sample.counts()[0] == {
        "eligible_games": 2,
        "eligible_boards": 2,
        "sample_games": 1,
        "sample_boards": 1,
    }
    assert sample.heaps[0][0][-1][0].future == 0
    coverage = Coverage()
    coverage.add(after_rows, codes, Counter({int(codes[0]): 4}), 4)
    assert coverage.export()["counts_by_bucket_0_1to4_gt4"][0] == [0, 1, 0]


def test_legal_counts_match_original_kernel_on_synthetic_boards():
    rng = np.random.default_rng(4489)
    for board in rng.integers(0, 12, (100, 16), dtype=np.int8):
        assert legal_count(board) == candidates(board)[2].sum()
    rows, codes = features(np.array([[10, 10] + [0] * 14, [0, 10, 10] + [0] * 13], np.int8))
    assert rows[:, 1].tolist() == [3, 3] and rows[:, 4].tolist() == [1, 0]
    assert codes[0] != codes[1]


def test_target_negative_count_bounds_and_rank_ties():
    stats = update_range()
    add_updates(
        stats,
        [
            {"target": [0, 0, -3, 0], "value": [0, 0, -1, 1]},
            {"target": [0, 0, -2, -1], "value": [0, 0, 0, 1]},
            {"target": [0, 0, 0, 1], "value": [0, 0, 0, 1]},
        ],
        8,
    )
    assert stats["target_negative_elements_lower"] == 9
    assert stats["target_negative_elements_upper"] == 15
    assert stats["negative_target_min_batches"] == 2 and stats["pooled_target_minimum"] == -3
    assert rankdata([-1, -1, 2]).tolist() == [1.5, 1.5, 3.0]
    assert gap([1, 1, -1]) == 0 and tau_b([1, 1, 0], [3, 3, 2]) == 1
    assert tau_b([1, 1], [2, 3]) is None


def test_interval_weights_games_instead_of_correlated_positions():
    result = cluster_interval(
        [10, 10, 10, 20],
        [1, 1, 1, 0],
        {
            "bootstrap_seed": 1,
            "bootstrap_draws": 100,
        },
        "diagnosis",
    )
    assert result == {"games": 2, "mean": 0.5, "ci95": [0.0, 1.0]}
