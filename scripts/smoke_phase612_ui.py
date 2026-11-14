"""Exercise 99 fast-two-ply boards in Chromium without research evaluation seeds."""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

from learning_2048_arena.arena import Arena, Models
from learning_2048_arena.server import ArenaServer


def main():
    root = Path("runs/phase612-ui")
    root.mkdir(parents=True, exist_ok=False)
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    models = Models(enable_phase61=True)
    if "V" not in models.items:
        raise ValueError("Arena V2 model unavailable")
    reference_models = json.loads(Path("configs/phase611-plan.json").read_text())["teachers"]
    arena = Arena(models, root, count=99)
    if arena.search_depth != 1:
        raise ValueError("Default search changed")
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
            if [int(x) if x else 0 for x in cells] != snapshot["detail"]["board"]:
                raise ValueError("Browser board differs")
            if page.locator(".board-card").count() != 99 or errors or not models.verify():
                raise ValueError("Arena browser smoke failed")
            page.screenshot(path=str(root / "fast-arena.png"))
            result = {
                "games": 99,
                "all_steps": 1,
                "browser_board_matches": True,
                "arena_model_sha256": models.items["V"]["model_sha256"],
                "arena_model_file": str(models.items["V"]["file"]),
                "evaluation_model_sha256": [x["sha256"] for x in reference_models.values()],
                "arena_model_is_evaluation_model": models.items["V"]["model_sha256"]
                in [x["sha256"] for x in reference_models.values()],
                "chosen_engine": snapshot["detail"]["decision"]["search_engine"],
                "screenshot": str(root / "fast-arena.png"),
                "errors": errors,
            }
        finally:
            browser.close()
    target = Path("artifacts/phase612/ui-smoke.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
