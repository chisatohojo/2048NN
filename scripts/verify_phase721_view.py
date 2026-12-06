"""Validate archived independent boards and high-tile seek without new gameplay."""

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase721_guard import ROOT
from scripts.phase721_study import EVALUATION
from scripts.phase721_view import archive_server


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    checked = 0
    errors = []
    with archive_server(0) as http, sync_playwright() as pw:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            browser = pw.chromium.launch(headless=True, args=["--disable-background-networking"])
            try:
                page = browser.new_page(viewport=ui.VIEW)
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"http://127.0.0.1:{http.server_port}")
                page.wait_for_selector("#study-model option", state="attached")
                assert page.locator("#study-model option").count() == 14
                assert page.locator("#study-seed option").count() == 200
                for count in (1, 4, 8):
                    page.select_option("#study-count", str(count))
                    page.wait_for_selector(f'#study-boards[data-mode="{count}"]')
                    page.locator("#study-seek").evaluate(
                        "e=>{e.value='40';e.dispatchEvent(new Event('input'));}"
                    )
                    ids = page.locator("#study-boards .card").evaluate_all(
                        "cs=>cs.map(c=>c.dataset.gameId)"
                    )
                    assert len(ids) == count
                    assert ui.equal_tiles(page, "#study-boards .board")
                    assert ui.viewport_fits(page, "#study-boards .card")
                    for identity in ids:
                        name, slot = identity.rsplit("-", 1)
                        game = pair(EVALUATION / name, int(slot), 0)["game"]
                        ui.same_board(
                            page,
                            f'[data-game-id="{identity}"] .tile',
                            decode_game(game, 12000)[min(40, game["step_count"])]["board"],
                        )
                        checked += 1
                    page.screenshot(path=ROOT / f"arena-{count}.png")
                high = read(ROOT / "high-tiles.json")["records"]
                if high:
                    page.select_option("#study-high", "0")
                    page.wait_for_function(
                        '(n)=>document.querySelector("#study-seek").value==String(n)',
                        arg=high[0]["step"] - 1,
                    )
                assert not errors, errors
            finally:
                browser.close()
        finally:
            http.shutdown()
            thread.join()
    write_json(
        ROOT / "view-audit.json",
        {
            "saved_boards_checked": checked,
            "modes": [1, 4, 8],
            "high_tile_seek": bool(high),
            "page_errors": errors,
            "new_games": 0,
        },
    )


if __name__ == "__main__":
    main()
