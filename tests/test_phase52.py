from pathlib import Path
from types import SimpleNamespace

import pytest
from playwright.sync_api import sync_playwright

from learning_2048_arena.arena import (
    HIGHLIGHT_FRAMES,
    MAX_HIGHLIGHTS,
    Arena,
    Game,
    Models,
    pack_frame,
    unpack_frame,
)
from learning_2048_arena.server import ArenaServer


@pytest.fixture(scope="module")
def models():
    return Models()


def full_game(arena):
    while not arena.waiting_round:
        arena.step()


@pytest.mark.parametrize("count", [1, 10])
def test_multiple_endless_cycles_and_policy_match(models, tmp_path, count):
    arena = Arena(models, tmp_path, count=count)
    arena.record = False
    arena.highlights_enabled = False
    arena.endless = arena.running = True
    used = set()
    wins = 0
    for cycle in range(1, 4):
        full_game(arena)
        assert arena.cycle == cycle and arena.completed_cycles == cycle
        for game in arena.games:
            assert game.seed not in used
            used.add(game.seed)
            expected = game.model["policy"].episode(game.seed)
            actions = [unpack_frame(frame)["action"] for frame in game.frames[1:]]
            assert actions == expected["actions"]
            assert game.env.score == expected["score"]
            wins += game.status == "won"
        assert arena.total_games == count * cycle
        assert arena.total_wins == wins
        assert arena.advance_cycle()
    assert arena.cycle == 4 and len(used) == count * 3
    assert models.verify()


def winning_game(arena):
    policy = arena.models.items["B"]["policy"]
    for seed in range(10**15 + 31000, 10**15 + 31020):
        reference = policy.episode(seed)
        if reference["won"]:
            arena.games[0] = Game(0, "B", seed, arena.models.items["B"])
            return reference
    raise AssertionError("No deterministic winning test game")


def test_highlight_frames_and_wait_until_finished(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    arena.record = False
    arena.endless = arena.running = True
    ref = winning_game(arena)
    full_game(arena)
    game = arena.games[0]
    assert game.status == "won" and game.env.score == ref["score"]
    assert len(arena.highlight_queue) == 1
    arena.take_highlight()
    highlight = arena.public_highlight()
    assert highlight["event"] == "2048達成"
    assert highlight["frames"] == [unpack_frame(f) for f in game.frames[-HIGHLIGHT_FRAMES:]]
    assert max(highlight["frames"][-2]["board"]) < 2048
    assert max(highlight["frames"][-1]["board"]) == 2048
    assert not arena.advance_cycle()
    arena.complete_highlight("wrong-id")
    assert not arena.advance_cycle()
    arena.complete_highlight(highlight["id"])
    assert arena.advance_cycle() and arena.cycle == 2


def test_near_loss_highlight_preserves_final_board(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    arena.record = False
    policy = arena.models.items["B"]["policy"]
    for seed in range(10**15 + 32000, 10**15 + 32100):
        reference = policy.episode(seed)
        if reference["game_over"] and reference["max_tile"] >= 1024:
            break
    else:
        raise AssertionError("No deterministic near-loss test game")
    arena.games[0] = Game(0, "B", seed, arena.models.items["B"])
    full_game(arena)
    arena.take_highlight()
    event = arena.public_highlight()
    assert event["event"] == "1024到達後の敗北"
    assert event["frames"][-1]["board"] == list(arena.games[0].board)
    assert event["frames"][-1]["score"] == reference["score"]


def test_highlight_queue_limit_priority_and_archive_independence(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    frame = pack_frame((1024,) + (0,) * 15, 100, 0)
    game = SimpleNamespace(
        status="over",
        board=(1024,) + (0,) * 15,
        index=0,
        family="B",
        seed=10**15 + 1,
        model=arena.models.items["B"],
        env=SimpleNamespace(score=100),
        moves=1,
        frames=[frame],
    )
    for i in range(MAX_HIGHLIGHTS + 5):
        game.index = i
        arena.enqueue_highlight(game)
    assert len(arena.highlight_queue) == MAX_HIGHLIGHTS and arena.dropped_highlights == 5
    game.status = "won"
    arena.enqueue_highlight(game)
    assert len(arena.highlight_queue) == MAX_HIGHLIGHTS and arena.dropped_highlights == 6
    arena.take_highlight()
    assert arena.active_highlight["status"] == "won"
    assert arena.archives.list() == []
    assert all(len(event["frames"]) <= HIGHLIGHT_FRAMES for event in arena.highlight_queue)


def test_controls_endless_highlight_and_manual_restart(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    server = ArenaServer(arena)
    try:
        server.command({"action": "endless", "value": True})
        server.command({"action": "highlights", "value": False})
        assert arena.endless and not arena.highlights_enabled
        with pytest.raises(ValueError):
            server.command({"action": "endless", "value": 1})
        arena.total_games = 42
        server.command({"action": "new", "mode": "challenge", "family": "B"})
        assert arena.total_games == 0 and arena.cycle == 1 and not arena.running
        assert arena.endless and not arena.highlights_enabled
    finally:
        server.http.server_close()


def test_disabling_highlights_releases_waiting_cycle(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    arena.record = False
    arena.endless = arena.running = True
    winning_game(arena)
    full_game(arena)
    arena.take_highlight()
    server = ArenaServer(arena)
    try:
        assert not arena.advance_cycle()
        server.command({"action": "highlights", "value": False})
        assert not arena.highlight_queue and arena.active_highlight is None
        assert arena.advance_cycle() and arena.cycle == 2
    finally:
        server.http.server_close()


def test_paused_endless_wait_requires_resume(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    arena.record = arena.highlights_enabled = False
    arena.endless = arena.running = True
    full_game(arena)
    server = ArenaServer(arena)
    try:
        server.command({"action": "pause"})
        assert not arena.advance_cycle() and arena.cycle == 1
        with pytest.raises(ValueError):
            server.command({"action": "step"})
        assert arena.total_games == 1 and arena.completed_cycles == 1
        server.command({"action": "play"})
        assert arena.advance_cycle() and arena.cycle == 2 and arena.running
    finally:
        server.http.server_close()


def test_finished_nonendless_cannot_resume_without_restart(models, tmp_path):
    arena = Arena(models, tmp_path, count=1)
    arena.record = arena.highlights_enabled = False
    full_game(arena)
    server = ArenaServer(arena)
    try:
        with pytest.raises(ValueError):
            server.command({"action": "play"})
        assert not arena.running
        server.command({"action": "endless", "value": True})
        server.command({"action": "play"})
        assert arena.advance_cycle() and arena.cycle == 2
    finally:
        server.http.server_close()


def test_browser_highlight_pause_speed_and_manual_selection(models, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path, count=1)
    arena.record = False
    winning_game(arena)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            with arena.lock:
                full_game(arena)
            page.wait_for_function(
                "document.querySelector('#focus-kicker').textContent.includes('HIGHLIGHT')"
            )
            assert "2048達成" in page.locator("#highlight-status").inner_text()
            page.locator("#highlight-pause").click()
            paused = page.locator("#highlight-status").inner_text()
            page.wait_for_timeout(650)
            assert page.locator("#highlight-status").inner_text() == paused
            page.locator("#highlight-speed").select_option("2")
            page.locator("#highlight-pause").click()
            page.wait_for_function(
                "previous => document.querySelector('#highlight-status').textContent !== previous",
                arg=paused,
            )
            page.locator(".board-card").first.click()
            page.wait_for_function("document.querySelector('#highlight-pause').hidden")
            page.wait_for_function(
                "document.querySelector('#focus-kicker').textContent === 'SELECTED GAME'"
            )
            assert not errors and models.verify()
        finally:
            browser.close()


def test_browser_finishes_highlight_before_endless_next_cycle(models, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path, count=1)
    arena.record = False
    winning_game(arena)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            page.locator("#highlight-speed").select_option("2")
            page.locator("#endless").check()
            with arena.lock:
                arena.running = True
                full_game(arena)
            page.wait_for_function(
                "document.querySelector('#focus-kicker').textContent.includes('HIGHLIGHT')"
            )
            assert arena.cycle == 1 and arena.waiting_round
            page.wait_for_function(
                "document.querySelector('#cycle').textContent === '2'", timeout=9000
            )
            assert arena.total_games == 1 and arena.total_wins == 1
        finally:
            browser.close()


@pytest.mark.parametrize("width", [375, 760, 1920])
def test_responsive_layout_and_light_loss_contrast(models, tmp_path, monkeypatch, width):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path, count=10)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": width, "height": 900})
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            page.locator("#theme").select_option("light")
            with arena.lock:
                arena.games[1].status = "over"
            page.wait_for_selector(".board-card.over")
            metrics = page.evaluate("""() => ({
              width: document.documentElement.scrollWidth,
              viewport: window.innerWidth,
              opacity: getComputedStyle(document.querySelector('.board-card.over')).opacity,
              filter: getComputedStyle(document.querySelector('.board-card.over')).filter
            })""")
            assert metrics["width"] <= metrics["viewport"]
            assert metrics["opacity"] == "1" and metrics["filter"] == "none"
        finally:
            browser.close()
