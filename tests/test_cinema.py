"""Film authenticity and animation semantics, independent of recorded research data."""

import copy
import json
import urllib.error
import urllib.request
from threading import Thread

import pytest

from learning_2048.cinema.server import server
from learning_2048.cinema.story import goal_index, motion, series, validate_story


@pytest.mark.parametrize("action", range(4))
def test_animation_paths_preserve_every_original_tile(action):
    board = [2, 2, 4, 4, 0, 2, 0, 2, 8, 8, 0, 0, 0, 0, 0, 0]
    data = motion(board, action)
    assert sorted(p["from"] for p in data["paths"]) == [i for i, v in enumerate(board) if v]
    totals = [0] * 16
    for path in data["paths"]:
        totals[path["to"]] += path["value"]
    assert totals == data["after"]


def test_animation_does_not_merge_newly_created_tile_twice():
    data = motion([2, 2, 4, 0] + [0] * 12, 3)
    assert data["after"][:4] == [4, 4, 0, 0]
    assert data["reward"] == 4


def film():
    return {
        "schema": 1,
        "main_lineage": 0,
        "clips": {
            "a": {"frames": [{"board": [2048, 2048] + [0] * 14}, {"board": [4096] + [0] * 15}]}
        },
        "scenes": [
            {"kind": "training", "duration": 3, "episode": 1, "depth": 1, "lineage": 0},
            {"kind": "attack", "duration": 4, "depth": 2, "updates_enabled": False, "clips": ["a"]},
        ],
    }


def test_recorded_goal_is_required():
    data = film()
    assert validate_story(data)
    data["clips"]["a"]["frames"][-1]["board"][0] = 2048
    with pytest.raises(ValueError, match="Goal"):
        validate_story(data)


def test_stops_at_first_goal_instead_of_continuing_for_a_better_score():
    data = film()
    data["clips"]["a"]["frames"].append(copy.deepcopy(data["clips"]["a"]["frames"][-1]))
    with pytest.raises(ValueError, match="Goal"):
        validate_story(data)


def test_hidden_lineage_switch_is_rejected():
    data = film()
    data["main_lineage"] = 1
    with pytest.raises(ValueError, match="lineage"):
        validate_story(data)


def test_learning_chronology_cannot_go_backwards():
    data = film()
    data["scenes"].insert(1, copy.deepcopy(data["scenes"][0]))
    with pytest.raises(ValueError, match="chronology"):
        validate_story(data)


@pytest.mark.parametrize("field,value", [("depth", 1), ("updates_enabled", True)])
def test_frozen_gameplay_cannot_be_presented_as_learning(field, value):
    data = film()
    data["scenes"][-1][field] = value
    with pytest.raises(ValueError, match="frozen"):
        validate_story(data)


def test_learning_curves_use_all_real_scores_not_only_the_selected_clips():
    values = list(range(1, 41))
    data = series(values, [128] * 20 + [256] * 20, [3] * 40)
    assert data[0] == [1, 1, 1, 128, 3]
    assert data[29][1] == 15.5
    assert data[39] == [40, 25.5, 40, 256, 120]


def test_goal_detection_never_uses_score_as_evidence():
    assert goal_index([{"board": [2048] * 16, "score": 999999}]) is None


@pytest.mark.parametrize("invalid_host", [True, False])
def test_archive_server_rejects_cross_host_and_unknown_paths(tmp_path, invalid_host):
    path = tmp_path / "film.json"
    path.write_text(json.dumps(film()), encoding="utf8")
    with server(path, 0) as http:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            route = "api/movie" if invalid_host else "../README.md"
            request = urllib.request.Request(
                f"http://127.0.0.1:{http.server_port}/{route}",
                headers={"Host": "example.com"} if invalid_host else {},
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(request, timeout=5)
            assert exc.value.code == (403 if invalid_host else 404)
        finally:
            http.shutdown()
            thread.join()
