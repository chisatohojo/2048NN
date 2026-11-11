from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from learning_2048_arena.arena import Arena, Models
from learning_2048_arena.server import ArenaServer


@pytest.fixture(scope="module")
def models():
    return Models()


@pytest.fixture
def page_and_arena(models, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path, count=10)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.add_init_script("window.__fakeNow = 0; performance.now = () => window.__fakeNow;")
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            yield page, arena
        finally:
            browser.close()


def test_candidate_priority_and_recent_history(page_and_arena):
    page, _ = page_and_arena
    result = page.evaluate("""() => {
      const games = [
        {index: 0, status: 'playing', max_tile: 64, score: 100},
        {index: 1, status: 'won', max_tile: 2048, score: 1000},
        {index: 2, status: 'over', max_tile: 512, score: 200},
        {index: 3, status: 'playing', max_tile: 1024, score: 400},
        {index: 4, status: 'playing', max_tile: 128, score: 600},
        {index: 5, status: 'playing', max_tile: 64, score: 10}
      ];
      const events = {1: {status: 'won', at: 9500}, 2: {status: 'over', at: 9900}};
      return [
        __arenaPickCandidate(games, 0, [], {}, events, 10000),
        __arenaPickCandidate(games, 0, [], {1: 9600}, events, 10000),
        __arenaPickCandidate(games, 0, [], {}, events, 18001),
        __arenaPickCandidate(games, 0, [3], {}, {}, 18001),
        __arenaPickCandidate(games.map(g => ({...g, status: 'over'})), 0, [], {}, {}, 18001)
      ];
    }""")
    assert result == [1, 2, 3, 4, None]


def test_new_win_is_picked_by_the_running_page(page_and_arena):
    page, arena = page_and_arena
    page.locator("#pick-interval").select_option("3")
    page.locator("#auto-pick").select_option("on")
    with arena.lock:
        arena.games[3].status = "won"
    page.evaluate("window.__fakeNow = 1000")
    page.wait_for_function("document.querySelector('#won-count').textContent === '1'")
    page.evaluate("window.__fakeNow = 3100")
    page.wait_for_function("document.querySelector('#focus-title').textContent === 'BOARD 04'")


def test_auto_manual_delay_interval_and_controls(page_and_arena):
    page, arena = page_and_arena
    page.locator("#pick-interval").select_option("3")
    page.locator("#auto-pick").select_option("on")
    page.evaluate("window.__fakeNow = 3100")
    page.wait_for_function("document.querySelector('#focus-title').textContent !== 'BOARD 01'")
    page.evaluate("window.__fakeNow = 4000")
    page.locator(".board-card").nth(2).click()
    page.wait_for_function("document.querySelector('#focus-title').textContent === 'BOARD 03'")
    page.wait_for_function(
        "document.querySelector('#pick-status').textContent.includes('手動優先')"
    )
    page.evaluate("window.__fakeNow = 13999")
    page.wait_for_timeout(400)
    assert page.locator("#focus-title").inner_text() == "BOARD 03"
    page.evaluate("window.__fakeNow = 14001")
    page.wait_for_function("document.querySelector('#focus-title').textContent !== 'BOARD 03'")
    page.locator("#pick-interval").select_option("10")
    selected = page.locator("#focus-title").inner_text()
    page.evaluate("window.__fakeNow = 23000")
    page.wait_for_timeout(400)
    assert page.locator("#focus-title").inner_text() == selected
    page.locator("#step").click()
    page.wait_for_function("document.querySelector('#rounds').textContent === '1'")
    page.locator("#play").click()
    page.wait_for_function("document.querySelector('#pause').disabled === false")
    page.locator("#pause").click()
    page.wait_for_function("document.querySelector('#step').disabled === false")
    page.locator("#restart").click()
    page.wait_for_function("document.querySelector('#rounds').textContent === '0'")
    assert not arena.running
    assert arena.models.verify()


def test_replay_suspends_auto_pick(page_and_arena):
    page, _ = page_and_arena
    page.locator("#auto-pick").select_option("on")
    page.locator("#step").click()
    page.wait_for_function("document.querySelector('#rounds').textContent === '1'")
    page.locator("#history-open").click()
    page.locator("#save-selected").click()
    page.locator(".history-item button").first.click()
    page.wait_for_function("document.querySelector('#focus-title').textContent === 'REPLAY'")
    page.evaluate("window.__fakeNow = 20000")
    page.wait_for_timeout(400)
    assert page.locator("#focus-title").inner_text() == "REPLAY"
    assert "リプレイ" in page.locator("#pick-status").inner_text()
    page.locator("#replay-close").click()
    page.wait_for_function("document.querySelector('#focus-title').textContent !== 'REPLAY'")


def test_overlapping_selections_end_on_latest_manual_choice(page_and_arena):
    page, arena = page_and_arena
    page.evaluate("""() => {
      const original = window.fetch;
      window.fetch = async (url, options) => {
        if (options?.body && JSON.parse(options.body).index === 1) {
          await new Promise(resolve => setTimeout(resolve, 400));
        }
        return original(url, options);
      };
    }""")
    page.locator(".board-card").nth(1).click()
    page.wait_for_timeout(50)
    page.locator(".board-card").nth(2).click()
    page.wait_for_function("document.querySelector('#focus-title').textContent === 'BOARD 03'")
    page.wait_for_timeout(700)
    assert page.locator("#focus-title").inner_text() == "BOARD 03"
    assert arena.selected == 2


def test_theme_change_does_not_stop_game_or_modify_weights(page_and_arena):
    page, arena = page_and_arena
    page.locator("#play").click()
    page.wait_for_function("Number(document.querySelector('#rounds').textContent) >= 1")
    before = arena.rounds
    page.locator("#theme").select_option("light")
    page.wait_for_function(
        "previous => Number(document.querySelector('#rounds').textContent) > previous",
        arg=before,
    )
    assert arena.models.verify()


def test_theme_persists_in_persistent_profile_and_invalid_value(models, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(models, tmp_path / "arena", count=1)
    profile = tmp_path / "profile"
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        for attempt in range(2):
            context = playwright.chromium.launch_persistent_context(str(profile), headless=True)
            try:
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(server.url, wait_until="domcontentloaded")
                page.wait_for_selector(".board-card")
                if attempt == 0:
                    assert page.locator("html").get_attribute("data-theme") == "dark"
                    page.locator("#theme").select_option("light")
                    assert page.evaluate("localStorage.getItem('arena-theme')") == "light"
                else:
                    assert page.locator("#theme").input_value() == "light"
                    assert page.locator("html").get_attribute("data-theme") == "light"
                    page.evaluate("localStorage.setItem('arena-theme', 'invalid')")
                    page.reload(wait_until="domcontentloaded")
                    assert page.locator("html").get_attribute("data-theme") == "dark"
                    assert page.locator("#theme").input_value() == "dark"
                    assert page.evaluate("localStorage.getItem('arena-theme')") == "dark"
            finally:
                context.close()


def test_unavailable_storage_falls_back_safely(page_and_arena):
    page, _ = page_and_arena
    page.add_init_script("Object.defineProperty(window, 'localStorage', {get() {throw Error();}})")
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector(".board-card")
    assert page.locator("html").get_attribute("data-theme") == "dark"
    page.locator("#theme").select_option("light")
    assert page.locator("html").get_attribute("data-theme") == "light"
