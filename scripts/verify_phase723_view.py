"""Verify1/4/8 archived technical panels; starts zero games."""

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase723_guard import ROOT, RUN
from scripts.phase723_view import archive_server


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    checked = 0
    errors = []
    with archive_server(0) as http, sync_playwright() as pw:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport=ui.VIEW)
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"http://127.0.0.1:{http.server_port}")
                page.wait_for_selector("#study-model option", state="attached")
                assert page.locator("#study-model option").count() == 4
                assert page.locator("#study-seed option").count() == 31
                for count in (1, 4, 8):
                    page.select_option("#study-count", str(count))
                    page.wait_for_function(
                        "n=>document.querySelector('#study-boards').dataset.mode===String(n) && "
                        "document.querySelectorAll('#study-boards .card').length===n && "
                        "document.querySelector('#study-replay').getAttribute('aria-busy')==='false'",
                        arg=count,
                    )
                    page.locator("#study-seek").evaluate(
                        "e=>{e.value='40';e.dispatchEvent(new Event('input'));}"
                    )
                    ids = page.locator("#study-boards .card").evaluate_all(
                        "cs=>cs.map(c=>c.dataset.gameId)"
                    )
                    assert len(ids) == len(set(ids)) == count
                    for identity in ids:
                        cell, slot = identity.split("-")
                        game = pair(RUN / "technical" / f"{cell}-0" / "games", int(slot), 0)["game"]
                        ui.same_board(
                            page,
                            f'[data-game-id="{identity}"] .tile',
                            decode_game(game, 12000)[min(40, game["step_count"])]["board"],
                        )
                        checked += 1
                    assert ui.equal_tiles(page, "#study-boards .board")
                    assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
                    page.screenshot(path=ROOT / f"arena-technical-{count}.png")
                catalog = page.request.get(
                    f"http://127.0.0.1:{http.server_port}/api/catalog"
                ).json()
                high = catalog["high"]
                if high:
                    r = high[0]
                    page.select_option("#study-high", "0")
                    page.wait_for_function(
                        "n=>document.querySelector('#study-seek').value===String(n)",
                        arg=r["step"] - 1,
                    )
                    game = pair(RUN / "technical" / f"{r['cell']}-0" / "games", r["slot"], 0)[
                        "game"
                    ]
                    ui.same_board(
                        page,
                        "#study-boards .tile",
                        decode_game(game, 12000)[r["step"] - 1]["board"],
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
            "modes": [1, 4, 8],
            "saved_boards_checked": checked,
            "new_games": 0,
            "scope": "technical only; no formal evaluation",
            "page_errors": errors,
            "high_tile_seek": bool(high),
        },
    )


if __name__ == "__main__":
    main()
