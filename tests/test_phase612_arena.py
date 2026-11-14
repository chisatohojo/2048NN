import time

import pytest

from learning_2048_arena.arena import Arena, Models
from learning_2048_arena.server import ArenaServer
from learning_2048_phase64.spectate import decision


def test_fast_arena_decision_equals_reference():
    models = Models(enable_phase61=True)
    if "V" not in models.items:
        pytest.skip("V2 model unavailable")
    weights = models.items["V"]["policy"].weights
    board = (2, 2, 4, 0, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for goal in (0, 2048, 4096, 8192):
        for tie in (0.0, 0.37, 0.99):
            a = decision(weights, board, tie, goal, False)
            b = decision(weights, board, tie, goal, False, True)
            assert a["action"] == b["action"] and a["nodes"] == b["nodes"]
            assert a["choices"] == b["choices"]
            assert b["depth"] == 2 and b["search_engine"] == "optimized"
    assert models.verify()


def test_99_fast_worker_pause_step_restart_and_endless(tmp_path):
    models = Models(enable_phase61=True)
    if "V" not in models.items:
        pytest.skip("V2 model unavailable")
    arena = Arena(models, tmp_path, count=99)
    assert arena.search_depth == 1
    with ArenaServer(arena) as server:
        with arena.lock:
            server.command(
                {
                    "action": "new",
                    "mode": "challenge",
                    "family": "V",
                    "goal": 2048,
                    "max_steps": 2,
                    "search_depth": 3,
                }
            )
            game = arena.games[0]
            expected = decision(
                game.model["policy"].weights, game.board, game.ties[0], game.goal, False
            )
            server.command({"action": "step"})
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            with arena.lock:
                if not arena.manual_pending:
                    assert all(g.moves == 1 for g in arena.games)
                    got = arena.games[0].last_decision
                    assert got["action"] == expected["action"]
                    assert (
                        got["choices"] == expected["choices"] and got["nodes"] == expected["nodes"]
                    )
                    assert got["search_engine"] == "optimized"
                    assert tuple(arena.games[0].env._board) == arena.games[0].board
                    arena.enqueue_highlight(arena.games[0], 2048)
                    arena.take_highlight()
                    highlight = arena.public_highlight()
                    assert tuple(highlight["frames"][-1]["board"]) == arena.games[0].board
                    arena.complete_highlight(highlight["id"])
                    break
            time.sleep(0.01)
        else:
            pytest.fail("Fast manual step did not complete")
        with arena.lock:
            server.command({"action": "endless", "value": True})
            server.command({"action": "highlights", "value": False})
            server.command({"action": "play"})
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            with arena.lock:
                if arena.cycle >= 2:
                    assert arena.search_depth == 3
                    server.command({"action": "pause"})
                    server.command(
                        {
                            "action": "new",
                            "mode": "challenge",
                            "family": "A",
                            "goal": 2048,
                            "max_steps": 2,
                            "search_depth": 1,
                        }
                    )
                    assert arena.search_depth == 1 and all(g.family == "A" for g in arena.games)
                    break
            time.sleep(0.01)
        else:
            pytest.fail("Endless cycle did not advance")
        assert models.verify()
    assert not server.sim_thread.is_alive() and not server.server_thread.is_alive()


def test_browser_fast_99_matches_python_snapshot(tmp_path, monkeypatch):
    from pathlib import Path

    from playwright.sync_api import sync_playwright

    models = Models(enable_phase61=True)
    if "V" not in models.items:
        pytest.skip("V2 model unavailable")
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path, count=99)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            page.locator("#family").select_option("V")
            page.locator("#search-depth").select_option("3")
            page.locator("#restart").click()
            page.wait_for_function(
                "fetch('/api/state').then(r => r.json()).then(s => s.search_depth === 3)"
            )
            page.locator("#step").click()
            page.wait_for_function(
                "fetch('/api/state').then(r => r.json())"
                ".then(s => s.games.every(g => g.moves === 1))",
                timeout=25000,
            )
            page.wait_for_function("document.querySelector('#chosen').textContent.includes('fast')")
            page.wait_for_timeout(300)
            snapshot = page.evaluate("fetch('/api/state').then(r => r.json())")
            cells = page.locator("#focus-board > span").all_text_contents()
            assert [int(x) if x else 0 for x in cells] == snapshot["detail"]["board"]
            assert page.locator(".board-card").count() == 99
            page.screenshot(path=str(tmp_path / "fast-arena.png"))
            assert not errors and models.verify()
        finally:
            browser.close()
