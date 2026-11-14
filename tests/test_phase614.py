"""Regression tests for the common prefix and paired frozen-search branches."""

import numpy as np

from learning_2048_phase610.expectimax_fast import play2
from scripts.analyze_phase614 import analyze
from scripts.experiment_phase614 import new_game
from scripts.phase613_core import initial, streams
from scripts.phase613r_store import Store
from scripts.phase614_core import advance614


def test_common_prefix_and_two_ply_continuation_match_reference():
    weights = np.zeros((17, 65536))
    chance, ties = streams(153000000000001, 400)
    old = play2(weights, chance, ties, 0)
    first = advance614(weights, initial(chance), 0, False, 0, chance, ties, 100,
                       False, True, 10.893623104348627, 10000)
    if not first[-2] and not first[-1]:
        second = advance614(weights, first[0], first[1], first[2], len(first[3]),
                            chance, ties, 400-len(first[3]), False, False,
                            10.893623104348627, 10000)
        actions = np.concatenate((first[3], second[3]))
        assert second[1] == old[0]
    else:
        actions = first[3]
        if first[-1] and not first[-2]:
            second = advance614(weights, first[0], first[1], first[2], len(first[3]),
                                chance, ties, 400-len(first[3]), False, False,
                                10.893623104348627, 10000)
            actions = np.concatenate((actions, second[3]))
            assert second[1] == old[0]
        else:
            assert first[1] == old[0]
    np.testing.assert_array_equal(actions, old[7])


def test_selective_segment_is_deterministic_and_bounded():
    weights = np.zeros((17, 65536))
    chance, ties = streams(153000000000002, 30)
    args = (weights, initial(chance), 0, False, 0, chance, ties, 30,
            True, False, 10.893623104348627, 10000)
    a = advance614(*args)
    b = advance614(*args)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[3], b[3])
    assert a[1] == b[1] and a[7] >= a[8]


def test_real_initial_board_checkpoint_is_serializable(tmp_path):
    chance, _ = streams(153000000000003)
    state = {"id": "0/0", "prefix": new_game(initial(chance))}
    st = Store(tmp_path)
    st.save(0, 0, state)
    assert st.load()[0][1] == state


def test_conditional_comparison_direction_and_denominator():
    rows = []
    for j in range(2):
        for i in range(5):
            def branch(win):
                return {"reached_8192": win, "reached_16384": False, "over": True,
                        "truncated": False, "steps": 1, "score": 0, "nodes": 1,
                        "seconds": 0.1, "triggers": 0, "fallbacks": 0}
            rows.append({"id": f"{j}/{i}", "reached_4096": True, "reached_2048": True,
                         "branches": {"A": branch(False), "B": branch(j == 0)},
                         "elapsed": 1, "rss": 1})
    result = analyze(rows)
    assert result["conditions"]["B"]["conditional_8192_rate"] == 0.5
    assert result["B_minus_A_conditional"]["difference"] == 0.5
