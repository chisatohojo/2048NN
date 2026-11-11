"""Reproducible Phase 5 operational benchmark; creates new spectator seeds only."""

import json
import os
import time
import uuid
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

from learning_2048_arena.arena import Arena, Models, unpack_frame
from learning_2048_arena.server import ArenaServer

ROOT = Path("runs/phase5-verification") / uuid.uuid4().hex
OUTPUT = ROOT / "report"


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    ROOT.mkdir(parents=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    models = Models()
    process = psutil.Process()
    results = {"models": {k: v["model_sha256"] for k, v in models.items.items()}, "counts": {}}
    for count in (1, 10, 33):
        arena = Arena(models, ROOT / str(count), count=count, mode="versus")
        arena.record = False
        start = time.perf_counter()
        for _ in range(100):
            arena.step()
        elapsed = time.perf_counter() - start
        for game in arena.games:
            expected = game.model["policy"].episode(game.seed)
            actual = [unpack_frame(frame)["action"] for frame in game.frames[1:]]
            assert actual == expected["actions"][: game.moves]
        results["counts"][str(count)] = {
            "actions": arena.steps,
            "seconds": elapsed,
            "actions_per_second": arena.steps / elapsed,
            "all_actions_match_existing_policy": True,
        }
    arena = Arena(models, ROOT / "99", count=99, mode="versus")
    peak_python = process.memory_info().rss
    peak_children = 0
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
            # Drive batches independently of the browser's 250 ms draw interval.
            while arena.rounds < 2000:
                with arena.lock:
                    for _ in range(20):
                        arena.step()
                page.wait_for_timeout(5)
                peak_python = max(peak_python, process.memory_info().rss)
                children = 0
                for child in process.children(recursive=True):
                    try:
                        children += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak_children = max(peak_children, children)
                statuses = {game.status for game in arena.games}
                if "won" in statuses and "over" in statuses and "playing" in statuses:
                    break
            assert {"won", "over", "playing"}.issubset({g.status for g in arena.games})
            selected = next(g.index for g in arena.games if g.status == "playing")
            page.locator(".board-card").nth(selected).click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUTPUT / "arena-99.png"), full_page=True)
            metrics = page.evaluate("window.__arenaMetrics")
            assert not errors and metrics["errors"] == 0
            assert len(browser.contexts) == 1 and len(browser.contexts[0].pages) == 1
            saved = arena.archives.list()
            for status in ("won", "over"):
                item = next(item for item in saved if item["status"] == status)
                page.locator("#history-open").click()
                page.locator(".history-item").filter(has_text=str(item["seed"])).locator(
                    "button"
                ).click()
                page.wait_for_function(
                    "document.querySelector('#focus-title').textContent === 'REPLAY'"
                )
                replay = arena.archives.get(item["id"])
                assert len(replay["frames"]) == replay["moves"] + 1
                page.locator("#replay-range").fill(str(replay["moves"]))
                assert page.locator("#focus-score").inner_text().replace(",", "") == str(
                    item["score"]
                )
                page.locator("#replay-close").click()
            for game in arena.games:
                reference = game.model["policy"].episode(game.seed)
                actions = [unpack_frame(frame)["action"] for frame in game.frames[1:]]
                assert actions == reference["actions"][: game.moves]
                if game.status != "playing":
                    assert game.env.score == reference["score"]
                    assert (game.status == "won") == reference["won"]
            results["counts"]["99"] = {
                "rounds": arena.rounds,
                "actions": arena.steps,
                "simulation_seconds": arena.step_seconds,
                "actions_per_simulation_second": arena.steps / arena.step_seconds,
                "elapsed_seconds": time.perf_counter() - started,
                "statuses": arena.snapshot()["counts"],
                "all_actions_match_existing_policy": True,
                "python_peak_rss_bytes": peak_python,
                "browser_and_driver_peak_sum_rss_bytes": peak_children,
                "renderer": metrics,
                "browser_pages": 1,
                "replay_won_and_over": True,
            }
        finally:
            browser.close()
    assert models.verify()
    results["model_files_and_weights_unchanged"] = True
    (OUTPUT / "benchmark.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Artifacts: {OUTPUT}")


if __name__ == "__main__":
    main()
