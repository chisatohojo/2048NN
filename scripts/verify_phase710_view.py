"""Exercise the saved neural games using Chromium at 1920 by 1080."""

import json
import os
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import pair
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase710_config import ARTIFACTS, RUN, load_plan
from scripts.phase710_view import archive_server


def compare(page, url, left, right, screenshot):
    page.goto(url + "/independent")
    page.wait_for_selector("#study-left")
    assert page.locator("#study-left option").count() == 15
    assert page.locator("#study-seed option").count() == 200
    page.select_option("#study-left", left)
    page.select_option("#study-right", right)
    page.select_option("#study-seed", "199")
    for name in (left, right):
        page.wait_for_selector(f'[data-game-id="{name}-0199"]')
    assert ui.equal_tiles(page, "#study-boards .board")
    assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
    page.click("#study-last")
    for name in (left, right):
        row = pair(RUN / "evaluation" / name, 199, 0)
        ui.same_board(page, f'[data-game-id="{row["id"]}"] .tile', row["game"]["finish"]["board"])
    page.screenshot(path=ARTIFACTS / screenshot)


def records(page, url, growth):
    page.goto(url + "/records")
    page.wait_for_selector('[data-game-id="highest-independent"]')
    best = growth["highest_independent"]
    row = pair(RUN / "evaluation" / best["condition"], best["slot"], 0)
    page.click("#study-last")
    ui.same_board(page, "#study-boards .tile", row["game"]["finish"]["board"])
    page.screenshot(path=ARTIFACTS / "arena-record.png")
    page.select_option("#study-record", "neural-1-middle_game")
    page.wait_for_selector('[data-game-id="neural-1-middle_game"]')
    pointer = growth["training"][0]["middle_game"]
    row = pair(RUN / "neural-1" / "checkpoints", pointer["checkpoint"], 0)
    game = row["games"][pointer["offset"]]["game"]
    ui.same_board(page, "#study-boards .tile", game["start"]["board"])
    page.click("#study-next")
    assert page.locator("#study-seek").input_value() == "1"
    page.screenshot(path=ARTIFACTS / "arena-midtraining.png")


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    growth = json.loads((ARTIFACTS / "results.json").read_bytes())
    with archive_server(load_plan(), 0) as http, sync_playwright() as p:
        thread = Thread(target=http.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}"
        try:
            browser = p.chromium.launch(headless=True, args=["--disable-background-networking"])
            try:
                page = browser.new_page(viewport=ui.VIEW)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                compare(page, url, "neural-1-initial-1", "neural-1-final-1", "arena-learning.png")
                compare(page, url, "neural-1-final-1", "neural-1-final-2", "arena-neural-depth.png")
                compare(page, url, "ga-899", "neural-1-final-2", "arena-ga-comparison.png")
                records(page, url, growth)
                assert not errors, errors
            finally:
                browser.close()
            with urlopen(url + "/growth-chart", timeout=5) as response:
                assert response.read(8) == b"\x89PNG\r\n\x1a\n"
            try:
                urlopen(Request(url + "/api/control", method="POST"), timeout=5)
            except HTTPError as error:
                assert error.code == 405
                error.close()
            else:
                raise AssertionError("Study archive accepted a write")
        finally:
            http.shutdown()
            thread.join()
    write_json(
        ARTIFACTS / "browser.json",
        {
            "viewport": ui.VIEW,
            "conditions": 15,
            "seeds": 200,
            "boards_compared": 8,
            "paired_training_depth_ga_and_records": True,
            "read_only": True,
        },
    )


if __name__ == "__main__":
    main()
