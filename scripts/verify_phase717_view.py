"""Check the shared replay arena against the saved Phase 7.17 boards."""

import os
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase717_config import ROOT, STUDY, read, registered
from scripts.phase717_view import archive_server


def independent(page, url, cap):
    page.goto(url + "/independent")
    page.wait_for_selector("#study-count")
    assert page.locator("#study-left option").count() == 12
    assert page.locator("#study-seed option").count() == 200
    page.select_option("#study-seed", "7")
    boards = 0
    for count in (1, 4, 8):
        page.select_option("#study-count", str(count))
        page.wait_for_selector(f'#study-boards[data-mode="{count}"] .card')
        page.wait_for_selector('[data-game-id$="-0007"]')
        ids = page.locator("#study-boards .card").evaluate_all(
            "cards => cards.map(card => card.dataset.gameId)"
        )
        assert len(set(ids)) == count
        page.locator("#study-seek").evaluate(
            "slider => { slider.value = '40'; slider.dispatchEvent(new Event('input')); }"
        )
        for identity in ids:
            name, slot = identity.rsplit("-", 1)
            assert int(slot) == 7
            game = pair(STUDY / "evaluation" / name, int(slot), 0)["game"]
            frame = decode_game(game, cap)[min(40, game["step_count"])]
            ui.same_board(page, f'[data-game-id="{identity}"] .tile', frame["board"])
            assert "Neural-2" in page.locator(f'[data-game-id="{identity}"] h3').inner_text()
            boards += 1
        assert ui.equal_tiles(page, "#study-boards .board")
        assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
        page.screenshot(path=ROOT / f"arena-{count}.png")
    return boards


def training(page, url, data, cap):
    page.goto(url + "/training")
    page.wait_for_selector('[data-game-id="phase717-local-01-train-0"]')
    page.select_option("#study-training-pair", "06")
    names = data["pairs"][-1]
    shared = min(data["training"][name]["games"] for name in names)
    page.select_option("#study-training-game", label=f"#{shared}")
    note = page.locator("#study-note").inner_text()
    for name in names:
        result = data["training"][name]
        assert f"{result['cpu_seconds']:.3f}" in note
        assert f"{result['games']:,}" in note
        slot = shared - 1
        selector = f'[data-game-id="{name}-train-{slot}"]'
        page.wait_for_selector(selector)
        checkpoint, offset = result["training_index"][slot]
        row = pair(STUDY / name / "checkpoints", checkpoint, 0)["games"][offset]
        ui.same_board(page, selector + " .tile", decode_game(row["game"], cap)[0]["board"])
    page.click("#study-next")
    assert page.locator("#study-seek").input_value() == "1"
    page.screenshot(path=ROOT / "arena-training.png")
    return len(names)


def high_tile(page, url, data, cap):
    page.goto(url + "/records")
    page.wait_for_selector("#study-record")
    choices = [p for result in data["evaluation"].values() for p in result["high_tiles"]]
    if not choices:
        return None
    high = max(choices, key=lambda p: p["max_tile"])
    name, slot = high["condition"], high["slot"]
    key = f"{name}-independent-high-{slot}"
    page.select_option("#study-record", key)
    page.wait_for_selector(f'[data-game-id="{key}"]')
    game = pair(STUDY / "evaluation" / name, slot, 0)["game"]
    seek = high["step_reached"] - 1
    assert page.locator("#study-seek").input_value() == str(seek)
    ui.same_board(page, "#study-boards .tile", decode_game(game, cap)[seek]["board"])
    page.screenshot(path=ROOT / "arena-high.png")
    return high["max_tile"]


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan, _ = registered()
    data = read(ROOT / "results.json")
    cap = plan["step_cap"]
    with archive_server(plan, 0) as http, sync_playwright() as playwright:
        thread = Thread(target=http.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}"
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            try:
                page = browser.new_page(viewport=ui.VIEW)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                count = independent(page, url, cap)
                fit = training(page, url, data, cap)
                high = high_tile(page, url, data, cap)
                assert not errors, errors
            finally:
                browser.close()
            for path in ("/growth-chart", "/growth-games"):
                with urlopen(url + path, timeout=5) as response:
                    assert response.read(8) == b"\x89PNG\r\n\x1a\n"
            try:
                urlopen(Request(url + "/api/control", method="POST"), timeout=5)
            except HTTPError as error:
                assert error.code == 405
                error.close()
            else:
                raise AssertionError("Archive accepted a write")
        finally:
            http.shutdown()
            thread.join()
    write_json(
        ROOT / "browser.json",
        {
            "viewport": ui.VIEW,
            "modes": [1, 4, 8],
            "evaluation_compared_boards": count,
            "training_compared_boards": fit,
            "evaluation_conditions": 12,
            "common_seeds": 200,
            "high_tile_verified": high,
            "graphs": ["CPU", "games"],
            "read_only": True,
        },
    )


if __name__ == "__main__":
    main()
