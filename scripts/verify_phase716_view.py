"""Compare the saved architecture study's browser tiles with Python replays."""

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
from scripts.phase716_config import ROOT, STUDY, read, registered
from scripts.phase716_view import archive_server


def evaluation(page, url, cap):
    page.goto(url + "/independent")
    page.wait_for_selector("#study-count")
    assert page.locator("#study-left option").count() == 12
    assert page.locator("#study-seed option").count() == 200
    page.select_option("#study-seed", "17")
    seen = 0
    for count in (1, 4, 8):
        page.select_option("#study-count", str(count))
        page.wait_for_selector(f'#study-boards[data-mode="{count}"] .card')
        page.wait_for_selector('[data-game-id$="-0017"]')
        ids = page.locator("#study-boards .card").evaluate_all(
            "cards => cards.map(card => card.dataset.gameId)"
        )
        assert len(set(ids)) == count
        page.locator("#study-seek").evaluate(
            "slider => { slider.value = '40'; slider.dispatchEvent(new Event('input')); }"
        )
        for identity in ids:
            condition, slot = identity.rsplit("-", 1)
            assert int(slot) == 17
            game = pair(STUDY / "evaluation" / condition, int(slot), 0)["game"]
            frame = decode_game(game, cap)[min(40, game["step_count"])]
            ui.same_board(page, f'[data-game-id="{identity}"] .tile', frame["board"])
            heading = page.locator(f'[data-game-id="{identity}"] h3').inner_text()
            assert ("MLP" if "-mlp-" in condition else "局所特徴") in heading
            assert f"Neural-{condition[-1]}" in heading
            seen += 1
        assert ui.equal_tiles(page, "#study-boards .board")
        assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
        page.screenshot(path=ROOT / f"arena-{count}.png")
    return seen


def train_and_high(page, url, data, cap):
    page.goto(url + "/training")
    page.wait_for_selector('[data-game-id="phase716-local-1-train-0"]')
    page.select_option("#study-training-pair", "3")
    page.select_option("#study-training-game", label="#1000")
    for arch in ("mlp", "local"):
        name = f"phase716-{arch}-3"
        identity = f"{name}-train-999"
        page.wait_for_selector(f'[data-game-id="{identity}"]')
        checkpoint, offset = data["training"][name]["training_index"][999]
        game = pair(STUDY / name / "checkpoints", checkpoint, 0)["games"][offset]["game"]
        ui.same_board(
            page, f'[data-game-id="{identity}"] .tile', decode_game(game, cap)[0]["board"]
        )
    page.click("#study-next")
    assert page.locator("#study-seek").input_value() == "1"
    page.screenshot(path=ROOT / "arena-training.png")

    page.goto(url + "/records")
    page.wait_for_selector("#study-record")
    choices = [p for result in data["evaluation"].values() for p in result["high_tiles"]]
    if not choices:
        return None
    high = max(choices, key=lambda p: p["max_tile"])
    condition, slot = high["condition"], high["slot"]
    key = f"{condition}-high-{slot}"
    page.select_option("#study-record", key)
    page.wait_for_selector(f'[data-game-id="{key}"]')
    game = pair(STUDY / "evaluation" / condition, slot, 0)["game"]
    seek = high["step_reached"] - 1
    assert page.locator("#study-seek").input_value() == str(seek)
    ui.same_board(page, "#study-boards .tile", decode_game(game, cap)[seek]["board"])
    page.screenshot(path=ROOT / "arena-high.png")
    return high["max_tile"]


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan, _ = registered()
    data = read(ROOT / "results.json")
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
                boards = evaluation(page, url, plan["step_cap"])
                high = train_and_high(page, url, data, plan["step_cap"])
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
                raise AssertionError("Archive accepted a write")
        finally:
            http.shutdown()
            thread.join()
    write_json(
        ROOT / "browser.json",
        {
            "viewport": ui.VIEW,
            "modes": [1, 4, 8],
            "evaluation_conditions": 12,
            "seeds": 200,
            "evaluation_boards_compared": boards,
            "training_boards_compared": 2,
            "high_tile_verified": high,
            "growth_graph": True,
            "read_only": True,
        },
    )


if __name__ == "__main__":
    main()
