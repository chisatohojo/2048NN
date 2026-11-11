"""Exercise endless spectator sessions with new observation seeds, never final seeds."""

import json
import os
import time
import uuid
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

from learning_2048_arena.arena import Arena, Models, unpack_frame
from learning_2048_arena.server import ArenaServer

ROOT = Path("runs/phase52-verification") / uuid.uuid4().hex


def assert_games_match(arena, used):
    for game in arena.games:
        assert game.seed not in used
        used.add(game.seed)
        reference = game.model["policy"].episode(game.seed)
        actions = [unpack_frame(frame)["action"] for frame in game.frames[1:]]
        assert actions == reference["actions"]
        assert game.env.score == reference["score"]
        assert (game.status == "won") == reference["won"]


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    ROOT.mkdir(parents=True)
    models = Models()
    arena = Arena(models, ROOT / "99", count=99, mode="versus")
    arena.record = False
    arena.endless = arena.running = True
    arena.speed = 30
    used = set()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    peak_children_rss = 0
    started = time.perf_counter()
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            assert page.locator(".board-card").count() == 99
            page.locator("#highlight-speed").select_option("2")
            captured = False
            while True:
                with arena.lock:
                    for _ in range(20):
                        if arena.waiting_round:
                            break
                        arena.step()
                    finished = arena.waiting_round
                page.wait_for_timeout(15)
                peak_rss = max(peak_rss, process.memory_info().rss)
                child_rss = 0
                for child in process.children(recursive=True):
                    try:
                        child_rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak_children_rss = max(peak_children_rss, child_rss)
                if not captured and page.locator("#highlight-pause").is_visible():
                    page.locator("#highlight-pause").click()
                    page.locator("#theme").select_option("light")
                    page.wait_for_timeout(300)
                    page.screenshot(path=str(ROOT / "endless-light.png"), full_page=True)
                    page.locator("#theme").select_option("dark")
                    page.wait_for_timeout(300)
                    page.screenshot(path=str(ROOT / "endless-dark.png"), full_page=True)
                    captured = True
                if finished:
                    break
            assert captured
            with arena.lock:
                assert arena.active_highlight and arena.cycle == 1 and arena.waiting_round
                first = {
                    "games": arena.total_games,
                    "wins": arena.total_wins,
                    "steps": arena.steps,
                    "simulation_seconds": arena.step_seconds,
                    "queue": len(arena.highlight_queue),
                    "dropped": arena.dropped_highlights,
                }
                assert_games_match(arena, used)
            page.wait_for_timeout(700)
            assert arena.cycle == 1 and arena.waiting_round
            page.locator("#highlights").uncheck()
            page.wait_for_function("document.querySelector('#cycle').textContent === '2'")
            while True:
                with arena.lock:
                    for _ in range(20):
                        if arena.waiting_round:
                            break
                        arena.step()
                    if arena.waiting_round:
                        arena.running = False
                        second = {
                            "games": arena.total_games,
                            "wins": arena.total_wins,
                            "steps": arena.steps,
                            "simulation_seconds": arena.step_seconds,
                            "completed_cycles": arena.completed_cycles,
                        }
                        assert_games_match(arena, used)
                        break
                page.wait_for_timeout(5)
                peak_rss = max(peak_rss, process.memory_info().rss)
            assert first["games"] == 99 and second["games"] == 198
            assert second["completed_cycles"] == 2 and len(used) == 198
            metrics = page.evaluate("window.__arenaMetrics")
            assert not errors and metrics["errors"] == 0 and models.verify()
        finally:
            browser.close()
    elapsed_99 = time.perf_counter() - started
    # A longer 10-board session samples RSS after each cycle. No archive or event grows per cycle.
    long_run = Arena(models, ROOT / "long", count=10)
    long_run.record = long_run.highlights_enabled = False
    long_run.endless = long_run.running = True
    rss = []
    long_start = time.perf_counter()
    for _ in range(20):
        while not long_run.waiting_round:
            long_run.step()
        rss.append(process.memory_info().rss)
        assert not long_run.highlight_queue and long_run.active_highlight is None
        assert long_run.advance_cycle()
    assert long_run.total_games == 200 and long_run.completed_cycles == 20
    result = {
        "99_game_cycles": [first, second],
        "unique_99_seeds": len(used),
        "all_actions_match_existing_inference": True,
        "highlight_blocked_round_transition": True,
        "manual_release_then_automatic_transition": True,
        "errors": errors,
        "elapsed_seconds_99": elapsed_99,
        "python_peak_rss_bytes_99": peak_rss,
        "browser_and_driver_peak_sum_rss_bytes": peak_children_rss,
        "browser_render": metrics,
        "long_run": {
            "cycles": 20,
            "games": 200,
            "rss_bytes_by_cycle": rss,
            "seconds": time.perf_counter() - long_start,
            "queue_max": len(long_run.highlight_queue),
        },
        "model_files_and_weights_unchanged": models.verify(),
        "note": (
            "Simulation was accelerated by directly stepping in batches; server advances cycles."
        ),
    }
    (ROOT / "verification.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("OUTPUT:", ROOT)


if __name__ == "__main__":
    main()
