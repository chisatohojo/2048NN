import base64
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from learning_2048.gen2.replay import decode_game, records
from learning_2048.gen2.replay_server import server
from scripts.phase613r_store import Store


def saved_game():
    return {
        "schema_version": 1,
        "start": {"schema_version": 1, "type": "game_start", "board": [2, 2] + [0] * 14},
        "finish": {"schema_version": 1, "type": "game_end", "board": [4, 2] + [0] * 14},
        "moves_b64": base64.b64encode(bytes([7])).decode(),
        "milestones": [{"schema_version": 1, "type": "tile_reached", "step": 1, "tile": 4}],
        "score": 4,
        "max_tile": 4,
        "step_count": 1,
        "end_reason": "step_cap",
    }


def test_saved_moves_need_no_rng_or_model():
    frames = decode_game(saved_game(), 1)
    assert frames[0]["board"][:2] == [2, 2]
    assert frames[1]["board"][:2] == [4, 2]
    assert frames[1]["score"] == 4 and frames[1]["spawn_cell"] == 1


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"schema_version": 2}, "Unknown"),
        ({"moves_b64": "Aw=="}, "Invalid move"),
        ({"moves_b64": "hw=="}, "Invalid move"),
        ({"score": 0}, "Final board"),
        ({"end_reason": "natural_game_over"}, "termination"),
    ],
)
def test_corrupt_or_unknown_replay(fields, message):
    with pytest.raises(ValueError, match=message):
        decode_game({**saved_game(), **fields}, 1)


def test_records_verify_checksums_and_detect_missing_pairs(tmp_path):
    with pytest.raises(ValueError, match="Missing archive"):
        list(records(tmp_path / "missing"))
    assert not (tmp_path / "missing").exists()
    commit = Store(tmp_path).save(0, 0, {"id": "example"})
    assert list(records(tmp_path))[0][1] == {"id": "example"}
    (tmp_path / commit["data"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash"):
        list(records(tmp_path))


def test_http_invalid_archive_still_shows_page():
    with server(ValueError("Bad archive checksum"), 0) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}"
            with urlopen(url, timeout=2) as response:
                assert b"EVOLUTION ARENA" in response.read()
            with pytest.raises(HTTPError) as error, urlopen(f"{url}/api/catalog", timeout=2):
                pass
            assert error.value.code == 422 and b"Bad archive checksum" in error.value.read()
            error.value.close()
        finally:
            http.shutdown()
            worker.join()
