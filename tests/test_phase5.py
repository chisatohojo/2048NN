from pathlib import Path

import numpy as np
import pytest
from playwright.sync_api import sync_playwright

from learning_2048_arena.arena import (
    SEED_BASE,
    SEED_RANGE,
    Arena,
    Game,
    Models,
    decision,
    unpack_frame,
)
from learning_2048_arena.server import ArenaServer


@pytest.fixture(scope="module")
def models():
    return Models()


@pytest.mark.parametrize("count", [1, 10, 33, 99])
def test_distinct_observation_games(models, tmp_path, count):
    arena = Arena(models, tmp_path, count=count, mode="versus")
    seeds = [game.seed for game in arena.games]
    assert len(set(seeds)) == count
    assert all(SEED_BASE <= seed < SEED_BASE + SEED_RANGE for seed in seeds)
    for _ in range(5):
        arena.step()
    for game in arena.games:
        ref = game.model["policy"].episode(game.seed)
        assert [unpack_frame(f)["action"] for f in game.frames[1:]] == ref["actions"][: game.moves]
    assert models.verify()


@pytest.mark.parametrize("family", ["A", "B", "C"])
def test_full_trajectory_matches_existing_inference(models, family):
    game = Game(0, family, 10**15 + 601, models.items[family])
    reference = game.model["policy"].episode(game.seed)
    while game.status == "playing":
        original = game.model["policy"].action_values(game.board)
        legal = game.next["choices"]
        for i, item in enumerate(legal):
            if item["legal"]:
                assert item["total"] == pytest.approx(original[i])
                assert item["total"] == pytest.approx(item["merge"] + item["value"] + item["bonus"])
        game.step()
    assert [unpack_frame(f)["action"] for f in game.frames[1:]] == reference["actions"]
    assert game.env.score == reference["score"]
    assert (game.status == "won") == reference["won"]


def test_restart_and_paired_seeds(models, tmp_path):
    arena = Arena(models, tmp_path, count=33)
    old = {g.seed for g in arena.games}
    arena.restart("paired", "B")
    assert old.isdisjoint({g.seed for g in arena.games})
    assert all(len({arena.games[i + j].seed for j in range(3)}) == 1 for i in range(0, 33, 3))
    assert [g.family for g in arena.games[:3]] == ["A", "B", "C"]
    assert not arena.running


def test_saved_replay_and_capacity(models, tmp_path, monkeypatch):
    import learning_2048_arena.arena as module

    monkeypatch.setattr(module, "MAX_ARCHIVES", 1)
    arena = Arena(models, tmp_path, count=1)
    arena.step()
    assert arena.archives.save(arena.games[0])
    item = arena.archives.list()[0]
    replay = arena.archives.get(item["id"])
    assert replay["frames"][-1]["board"] == list(arena.games[0].board)
    assert replay["model_sha256"] == arena.games[0].model["model_sha256"]
    assert not arena.archives.save(arena.games[0])
    with pytest.raises(ValueError):
        arena.archives.get("../bad")


def test_bonus_decision_is_unchanged(models):
    board = np.array([1024, 1024, 0, 0] + [0] * 12)
    for family in ("A", "B", "C"):
        policy = models.items[family]["policy"]
        details = decision(policy, board, 0.4)
        expected = policy.action_values(board)
        for i, item in enumerate(details["choices"]):
            if item["legal"]:
                assert item["total"] == pytest.approx(expected[i])
                assert item["bonus"] in (0, policy.inference_bonus)


def test_server_controls_and_shutdown(models, tmp_path):
    arena = Arena(models, tmp_path, count=2)
    with ArenaServer(arena) as server:
        with arena.lock:
            server.command({"action": "step"})
            assert all(g.moves == 1 for g in arena.games)
            server.command({"action": "select", "index": 1})
            server.command({"action": "save_selected"})
            assert len(arena.archives.list()) == 1
            server.command({"action": "speed", "value": 30})
            server.command({"action": "play"})
            with pytest.raises(ValueError):
                server.command({"action": "step"})
            server.command({"action": "pause"})
            with pytest.raises(ValueError):
                server.command({"action": "select", "index": 3})
            server.command({"action": "new", "mode": "versus", "family": "A"})
            assert arena.rounds == 0 and not arena.running
    assert not server.server_thread.is_alive() and not server.sim_thread.is_alive()


def test_browser_controls_and_replay(models, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path, count=10)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            assert page.locator(".board-card").count() == 10
            page.locator("#step").click()
            page.wait_for_function("document.querySelector('#rounds').textContent === '1'")
            page.locator(".board-card").nth(3).click()
            page.wait_for_function(
                "document.querySelector('#focus-title').textContent === 'BOARD 04'"
            )
            page.locator("#history-open").click()
            page.locator("#save-selected").click()
            page.locator(".history-item button").first.click()
            page.wait_for_function(
                "document.querySelector('#focus-title').textContent === 'REPLAY'"
            )
            assert page.locator("#focus-title").inner_text() == "REPLAY"
            page.locator("#replay-range").fill("1")
            assert page.locator("#replay-position").inner_text() == "1 / 1"
            page.locator("#replay-close").click()
            page.locator("#play").click()
            page.wait_for_timeout(300)
            page.locator("#pause").click()
            page.locator("#restart").click()
            page.wait_for_function("document.querySelector('#rounds').textContent === '0'")
            assert not errors
        finally:
            browser.close()
