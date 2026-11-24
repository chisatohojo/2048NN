import numpy as np
import pytest

from learning_2048.rules import move
from scripts.analyze_phase620 import observation
from scripts.phase620_features import INDEX, NAMES, replay, structural, trajectory_features
from scripts.summarize_phase620 import cross_phase, distribution, event


def test_merge_counts_scores_and_spawn_space_match_literal_rules():
    tiles = (1024, 1024, 1024, 1024, 4, 0, 4, 0, 8, 4, 2, 0, 0, 0, 0, 0)
    ranks = np.array([int(v).bit_length() - 1 if v else 0 for v in tiles], np.int8)
    _, features = structural(ranks)
    for action in range(4):
        after, score, legal = move(tiles, action)
        if legal:
            merges = sum(v != 0 for v in tiles) - sum(v != 0 for v in after)
            assert features[action].tolist() == [merges, merges - 1, merges, score]
        else:
            assert np.isnan(features[action]).all()


def test_blocked_large_pairs_are_distinguished_from_no_pairs():
    clear = np.array([10, 0, 0, 10] + [0] * 12, np.int8)
    blocked = clear.copy()
    blocked[1] = 1
    a, _ = structural(clear)
    b, _ = structural(blocked)
    assert (a[8], a[9], a[10], a[11]) == (1, 1, 0, 3)
    assert (b[8], b[9], b[10], b[11]) == (1, 0, 1, 3)
    clear[3] = 11
    no_pair, _ = structural(clear)
    assert no_pair[8] == 0 and np.isnan(no_pair[10]) and np.isnan(no_pair[11])


def test_geometry_features_are_rotation_invariant():
    b = np.array([12, 10, 9, 8, 10, 4, 3, 2, 1, 0, 1, 0, 0, 0, 0, 0], np.int8)
    f, _ = structural(b)
    rotated, _ = structural(np.rot90(b.reshape(4, 4)).flatten())
    assert np.allclose(f[:22], rotated[:22], equal_nan=True)
    assert f[INDEX["max_corner"]] == 1


def test_recorded_replay_does_not_call_policy_and_preserves_mass():
    b = np.array([11, 11] + [0] * 14, np.int8)
    chance = np.zeros((4, 2))
    boards, scores = replay(b, 17, 0, np.array([3], np.int8), chance)
    assert scores.tolist() == [17, 4113]
    assert boards[1].max() == 12
    assert sum(0 if v == 0 else 1 << int(v) for v in boards[1]) == 4098
    with pytest.raises(ValueError, match="Illegal saved action"):
        replay(np.array([1] + [0] * 15, np.int8), 0, 0, np.array([0], np.int8), chance)


def test_terminal_q_gap_is_missing_and_unrecorded_actions_are_not_selected():
    b = np.array([12, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2], np.int8)
    w = np.zeros((17, 16**4), np.float32)
    f, moves, q, _ = trajectory_features(
        w, b.reshape(1, 16), np.array([], np.int8), np.array([], np.float64), 0
    )
    assert f[0, INDEX["legal"]] == 0
    assert np.isnan(f[0, INDEX["q_gap"]]) and np.isnan(f[0, INDEX["selected_action"]])
    assert np.isnan(moves).all() and np.isnan(q).all()


def test_competing_events_and_landmark_exclusion():
    row = {"relative_step": 100, "post_moves": 450, "first8192_relative": 300, "natural_end": True}
    assert event(row) == "8192_first"
    assert event({**row, "first8192_relative": None}) == "natural_end_first"
    assert event({**row, "first8192_relative": 50}) == "already_success"
    assert event({**row, "first8192_relative": None, "natural_end": False}) == "censored"
    assert event({**row, "first8192_relative": None, "post_moves": 601}) == "event_free_500"


def test_future_observation_is_missing_without_imputation():
    meta = {"arrival_step": 1000, "post_moves": 0, "natural_end": True, "first8192_relative": None}
    boards = np.array([[12] + [0] * 15], np.int8)
    features = np.zeros((1, len(NAMES)))
    missing = observation(meta, "T+500", 500, boards, np.array([100]), features, [])
    assert not missing["available"] and missing["missing_reason"] == "after_end"
    assert "features" not in missing


def test_source_game_identity_requires_both_model_and_seed():
    a = [{"seed": 1, "model_sha256": "m", "prefix_action_sha256": "p"}]
    b = [{"seed": 2, "model_sha256": "m", "prefix_action_sha256": "q"}]
    result = cross_phase({"a": a, "b": b})["a/b"]
    assert result["same_model_hash_set"] and result["source_game_overlap"] == 0
    assert distribution([None, 1, 2, 3])["median"] == 2
