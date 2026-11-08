import hashlib
import json
import socket
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import psutil
import pytest

from learning_2048.rules import move, moves_available
from learning_2048_browser.browser import BrowserGame
from learning_2048_browser.cli import run
from learning_2048_browser.controller import Controller
from learning_2048_browser.server import UPSTREAM, SpectatorServer, verify_upstream
from learning_2048_browser.state import Inference, State, StateError, verify_transition
from learning_2048_phase14.model import NTuple


def state(board=(2, 2) + (0,) * 14, score=0, **changes):
    data = {
        "schema": 1,
        "board": list(board),
        "score": score,
        "max_tile": max(board),
        "won": max(board) >= 2048,
        "over": not moves_available(tuple(board)),
        "keep_playing": False,
    }
    data["terminated"] = data["won"] or data["over"]
    data.update(changes)
    return State.parse(data)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("browser-model") / "game-000000.npz"
    model = NTuple()
    model.weights[0, 123] = 7.0
    checksum = model.save(path)
    path.with_name("checkpoint-000000.json").write_text(
        json.dumps({"model_sha256": checksum, "games": 0, "steps": 0, "updates": 0})
    )
    return path


@pytest.fixture(scope="module")
def inference(model_path):
    return Inference(model_path)


@pytest.fixture
def browser():
    with (
        SpectatorServer() as server,
        BrowserGame(server.url, headless=True, fast_render=True) as game,
    ):
        yield server, game


def fixture_board(game, board, score=0, *, over=False, won=False):
    cells = [[None for _ in range(4)] for _ in range(4)]
    for i, value in enumerate(board):
        if value:
            x, y = i % 4, i // 4
            cells[x][y] = {"position": {"x": x, "y": y}, "value": value}
    saved = {
        "grid": {"size": 4, "cells": cells},
        "score": score,
        "over": over,
        "won": won,
        "keepPlaying": False,
    }
    # Test-only fixture uses the original documented persistence format, never a rule hook.
    game.frame.evaluate("saved => localStorage.setItem('gameState', JSON.stringify(saved))", saved)
    game.frame.goto(game.url + "/game/")
    game.frame.wait_for_function("() => {try {return !!observe2048.read();} catch {return false;}}")
    if game.fast_render:
        game.frame.add_style_tag(
            content=".tile,.tile-inner,.score-addition {animation-duration:0s!important;"
            "animation-delay:0s!important;transition-duration:0s!important}"
        )
    return game.read()


@pytest.mark.parametrize("action", range(4))
def test_keyboard_direction_reaches_game_after_parent_control_focus(browser, action):
    _, game = browser
    before = fixture_board(game, (0, 0, 0, 0, 0, 2, 2, 0, 0, 4, 0, 0, 0, 0, 0, 0))
    game.page.locator("#step").focus()  # Regression: focus remains outside the iframe.
    after = game.press(action)
    verify_transition(before, action, after)


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": 2},
        {"board": [0] * 16},
        {"board": [2] * 15},
        {"board": [3, 2] + [0] * 14},
        {"board": [True, 2] + [0] * 14},
        {"score": -4},
        {"score": 2},
        {"score": "4"},
        {"max_tile": 4},
        {"over": True},
        {"won": True},
        {"terminated": True},
    ],
)
def test_invalid_observations_are_rejected(changes):
    with pytest.raises(StateError):
        state(**changes)


def test_transition_accepts_exactly_one_new_tile_and_correct_merge_score():
    before = state()
    board = (4, 0, 0, 0, 0, 2) + (0,) * 10
    after = state(board, score=4)
    assert verify_transition(before, 3, after) == {"index": 5, "value": 2, "merge_score": 4}
    with pytest.raises(StateError):
        verify_transition(before, 3, state(board, score=8))
    with pytest.raises(StateError):
        verify_transition(before, 3, state((4, 2, 2) + (0,) * 13, score=4))
    with pytest.raises(StateError):
        verify_transition(state((2, 0, 0, 2) + (0,) * 12), 0, after)


def test_original_assets_match_fixed_commit_and_license():
    manifest = verify_upstream()
    old = json.loads(Path("third_party/2048/manifest.json").read_text())
    assert manifest["commit"] == old["commit"]
    for name in old["git_blob_sha1"]:
        assert (UPSTREAM / name).read_bytes() == (Path("third_party/2048") / name).read_bytes()


def test_saved_model_inference_matches_without_weight_mutation(inference):
    before = hashlib.sha256(inference.model.weights.tobytes()).hexdigest()
    original = inference.model.action_values(state().board)
    action, q = inference.select(state())
    assert original[action] == np.max(original)
    assert q == [float(v) if np.isfinite(v) else None for v in original]
    assert hashlib.sha256(inference.model.weights.tobytes()).hexdigest() == before
    with pytest.raises(ValueError):
        inference.model.weights[0, 0] = 1


def test_state_adapter_is_read_only_and_restart_is_original(browser):
    _, game = browser
    before = game.read()
    assert before.score == 0 and sum(v != 0 for v in before.board) == 2
    assert game.frame.evaluate(
        "Object.isFrozen(observe2048) && Object.isFrozen(observe2048.read().board)"
    )
    assert game.frame.evaluate("Object.keys(observe2048).sort()") == ["read", "settled"]
    after = game.restart()
    assert after.score == 0 and not after.terminated and sum(v != 0 for v in after.board) == 2


def test_visual_animation_wait_ignores_duplicate_dom_tiles():
    with SpectatorServer() as server, BrowserGame(server.url, headless=True) as game:
        before = fixture_board(game, (2, 2, 0, 0, 4, 4, 0, 0) + (0,) * 8)
        start = monotonic()
        after = game.press(3)
        assert monotonic() - start >= 0.12
        verify_transition(before, 3, after)
        assert game.frame.locator(".tile").count() > sum(v != 0 for v in after.board)
        assert (
            game.frame.evaluate(
                "document.querySelector('.tile-container').getAnimations({subtree:true})"
                ".filter(a=>a.playState==='running'||a.pending).length"
            )
            == 0
        )


def test_play_pause_step_speed_restart_and_stop(browser, inference):
    server, game = browser
    controller = Controller(game, inference, server, interval_ms=0)
    server.enqueue({"action": "step"})
    controller.tick()
    assert controller.moves == 1 and controller.mode == "paused"
    controller.tick()
    assert controller.moves == 1
    server.enqueue({"action": "play"})
    controller.tick()
    assert controller.moves == 2 and controller.mode == "playing"
    server.enqueue({"action": "pause"})
    controller.tick()
    assert controller.moves == 2 and controller.mode == "paused"
    server.enqueue({"action": "speed", "value": 700})
    controller.tick()
    assert controller.interval_ms == 700
    server.enqueue({"action": "new"})
    controller.tick()
    assert controller.moves == 0 and controller.state.score == 0
    server.enqueue({"action": "stop"})
    server.enqueue({"action": "play"})
    controller.tick()
    assert controller.mode == "stopped" and controller.moves == 0


def test_observation_error_and_external_moves_stop_without_more_keys(
    browser, inference, monkeypatch
):
    server, game = browser
    controller = Controller(game, inference, server)
    monkeypatch.setattr(game, "read", lambda **_: (_ for _ in ()).throw(StateError("bad snapshot")))
    server.enqueue({"action": "play"})
    controller.tick()
    assert controller.mode == "error" and controller.moves == 0
    controller.tick()
    assert controller.moves == 0


def test_win_autostop_then_explicit_manual_continue(browser, inference):
    server, game = browser
    fixture_board(game, (2048, 2) + (0,) * 14, score=20000, won=True)
    controller = Controller(game, inference, server, interval_ms=0)
    controller.tick()
    assert controller.mode == "won" and controller.moves == 0
    server.enqueue({"action": "play"})
    controller.tick()
    assert controller.mode == "won"
    server.enqueue({"action": "continue"})
    controller.tick()
    assert controller.mode == "manual" and controller.state.keep_playing
    assert controller.moves == 0


def test_local_server_rejects_unknown_commands_and_path_traversal():
    with SpectatorServer() as server:
        for data in ({"action": "write_state"}, {"action": "speed", "value": -1}):
            with pytest.raises(ValueError):
                server.enqueue(data)
        for path in ("/game/../../runs/phase14/game.npz", "/not-found"):
            with pytest.raises(HTTPError) as exc:
                urlopen(server.url + path)
            assert exc.value.code == 404
        req = Request(
            server.url + "/api/command",
            data=b'{"action":"play"}',
            headers={"Content-Type": "application/json", "Origin": "http://other.invalid"},
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(req)
        assert exc.value.code == 403


def test_owned_browser_and_server_close_after_exception():
    with pytest.raises(RuntimeError), SpectatorServer() as server:
        with BrowserGame(server.url, headless=True, fast_render=True) as game:
            port = server.http.server_port
            owned = list(game.owned_processes)
            raise RuntimeError("test cleanup")
    with socket.socket() as connection:
        assert connection.connect_ex(("127.0.0.1", port)) != 0
    assert all(
        not psutil.pid_exists(pid) or psutil.Process(pid).create_time() != created
        for pid, created in owned
    )


def test_real_spectator_buttons_reach_controller_and_update_panel(browser, inference):
    server, game = browser
    controller = Controller(game, inference, server, interval_ms=0)

    def pump(predicate):
        deadline = monotonic() + 3
        while not predicate() and monotonic() < deadline:
            controller.tick()
            game.page.wait_for_timeout(20)
        assert predicate()

    game.page.locator("#step").click()
    pump(lambda: controller.moves == 1)
    assert controller.mode == "paused"
    game.page.locator("#play").click()
    pump(lambda: controller.moves == 2)
    game.page.locator("#pause").click()
    pump(lambda: controller.mode == "paused")
    paused_moves = controller.moves
    assert 2 <= paused_moves <= 3  # An already-dispatched move may finish before pause is accepted.
    controller.tick()
    assert controller.moves == paused_moves
    game.page.locator("#speed").select_option("700")
    pump(lambda: controller.interval_ms == 700)
    game.page.locator("#new").click()
    pump(lambda: controller.game_number == 2)
    assert controller.moves == controller.state.score == 0
    game.page.locator("#stop").click()
    pump(lambda: controller.mode == "stopped")


def test_game_over_stays_stopped_and_unexpected_manual_changes_are_detected(browser, inference):
    server, game = browser
    controller = Controller(game, inference, server)
    original = controller.state
    action = next(a for a in range(4) if move(original.board, a)[2])
    game.press(action)
    controller.tick()
    assert controller.mode == "error" and controller.moves == 0
    board = tuple(2 if (r + c) % 2 == 0 else 4 for r in range(4) for c in range(4))
    fixture_board(game, board, over=True)
    controller = Controller(game, inference, server)
    controller.tick()
    assert controller.mode == "over" and controller.results[0]["over"]
    game.page.wait_for_timeout(250)
    assert game.page.locator("#continue").is_hidden()
    server.enqueue({"action": "step"})
    controller.tick()
    assert controller.moves == 0 and controller.mode == "over"


def test_window_close_during_observation_cleans_up_without_raising(
    model_path, tmp_path, monkeypatch
):
    original = BrowserGame.read
    calls = 0

    def close_on_second_read(self, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            self.page.close()
        return original(self, **kwargs)

    monkeypatch.setattr(BrowserGame, "read", close_on_second_read)
    summary = run(
        model=model_path,
        output=tmp_path / "closed",
        headless=True,
        fast_render=True,
        max_seconds=10,
    )
    assert summary["reason"] == "browser_closed"
    assert summary["server_closed"] and not summary["owned_processes_remaining"]
    assert summary["weights_unchanged"] and summary["model_file_unchanged"]
