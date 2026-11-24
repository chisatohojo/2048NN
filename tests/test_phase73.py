import json
import urllib.error
import urllib.request
from threading import Thread

import pytest

from learning_2048.gen2.live_archive import LiveArchive, pair
from learning_2048.gen2.live_state import LiveState
from scripts.phase73_live import make_server
from scripts.phase73_train import Trainer
from scripts.phase613r_store import Store


@pytest.fixture
def plan():
    return {
        "population_size": 4,
        "generation_seeds": [[2**104 + i] for i in (801, 802)],
        "step_cap": 30,
        "evolution_seed": 2**104 + 800,
    }


def test_ring_overflow_and_cursor_recovery():
    state = LiveState("test", 32, event_capacity=2)
    state.emit("board_update", update={"evaluated": 1})
    state.emit("game_finished")
    state.emit("checkpoint_committed")
    latest = state.snapshot(0)
    assert latest["resync"] and not latest["events"]
    assert latest["state"]["evaluated"] == latest["metrics"]["evicted_frames"] == 1
    assert [event["sequence"] for event in state.snapshot(1)["events"]] == [2, 3]
    assert not state.snapshot(3)["events"]
    assert state.snapshot(999)["resync"]


@pytest.mark.parametrize("stop_at", [2, 4])
def test_persistent_resume_reaches_identical_final(tmp_path, plan, stop_at):
    full = tmp_path / "full"
    Trainer(full, plan, LiveState("full", 4), lambda: None).run()
    resumed = tmp_path / "resumed"
    live = LiveState("resumed", 4)

    def guard():
        if live.data["completed_games"] >= stop_at and live.desired is None:
            live.request("stop")

    live.start(lambda: Trainer(resumed, plan, live, guard).run())
    live.worker.join(timeout=15)
    assert live.data["status"] == "STOPPED" and not live.data["finished"]
    previous = {file: file.read_bytes() for file in (resumed / "games").iterdir()}
    assert len(previous) == stop_at * 2
    live.start(lambda: Trainer(resumed, plan, live, lambda: None).run())
    live.worker.join(timeout=15)
    assert live.data["finished"]
    assert all(file.read_bytes() == value for file, value in previous.items())
    assert pair(resumed / "final", 0, 0) == pair(full / "final", 0, 0)
    archive = LiveArchive(resumed, plan)
    assert archive.catalog(2)["partial"]
    assert len(archive.generation(1, 2)["individuals"]) == 4
    with pytest.raises(KeyError):
        archive.generation(1, 1)
    assert archive.game("g001-game00000", 2)["frames"]


def test_orphaned_save_halts_and_retains_original(tmp_path, plan, monkeypatch):
    original = Store.save

    def interrupted(store, index, sequence, value):
        if store.root.name == "games":
            (store.root / "00000-00000.data").write_bytes(b"partial")
            raise OSError("simulated write interruption")
        original(store, index, sequence, value)

    monkeypatch.setattr(Store, "save", interrupted)
    state = LiveState("fault", 4)
    state.start(lambda: Trainer(tmp_path, plan, state, lambda: None).run())
    state.worker.join(timeout=10)
    assert state.data["status"] == "ERROR"
    assert "simulated write interruption" in state.data["error"]
    with pytest.raises(ValueError, match="Unpaired"):
        Trainer(tmp_path, plan, LiveState("restart", 4), lambda: None).run()
    assert (tmp_path / "games/00000-00000.data").read_bytes() == b"partial"


def test_local_control_validation(tmp_path, plan):
    calls = []
    with make_server(tmp_path, plan, LiveState("test", 4), lambda: calls.append(1), 0) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        root = f"http://127.0.0.1:{http.server_port}"
        try:
            with urllib.request.urlopen(root + "/api/live", timeout=2) as reply:
                token = json.load(reply)["control_token"]
            for origin, header in (("http://invalid.test", token), (root, "wrong")):
                request = urllib.request.Request(
                    root + "/api/control",
                    data=b'{"action":"start"}',
                    headers={
                        "Content-Type": "application/json",
                        "Origin": origin,
                        "X-Evolution-Token": header,
                    },
                )
                with (
                    pytest.raises(urllib.error.HTTPError) as error,
                    urllib.request.urlopen(request, timeout=2),
                ):
                    pass
                assert error.value.code == 403
                error.value.close()
            request = urllib.request.Request(
                root + "/api/control",
                data=b'{"action":"start"}',
                headers={
                    "Content-Type": "application/json",
                    "Origin": root,
                    "X-Evolution-Token": token,
                },
            )
            with urllib.request.urlopen(request, timeout=2) as reply:
                assert reply.status == 202
            assert calls == [1]
        finally:
            http.shutdown()
            thread.join()
