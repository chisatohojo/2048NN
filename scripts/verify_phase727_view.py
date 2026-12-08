"""Check1/4/8 saved evaluation panels, paired layout and high-tile seek in Chromium."""

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase727_guard import ROOT
from scripts.phase727_study import EVALUATION
from scripts.phase727_view import archive_server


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
                url = f"http://127.0.0.1:{http.server_port}"
                page.goto(url)
                page.wait_for_selector("#study-seed option", state="attached")
                assert page.locator("#study-seed option").count() == 200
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
                    stages = (500,) if count == 1 else (500, 1000, 2000, 3000)
                    expected = [
                        f"phase726-nt-online-{b}-games-{n}-0"
                        for b in range(1 if count != 8 else 2)
                        for n in stages
                    ]
                    assert ids == expected
                    for identity in ids:
                        name, slot = identity.rsplit("-", 1)
                        game = pair(EVALUATION / name, int(slot), 0)["game"]
                        ui.same_board(
                            page,
                            f'[data-game-id="{identity}"] .tile',
                            decode_game(game, 12000)[min(40, game["step_count"])]["board"],
                        )
                        checked += 1
                    assert ui.equal_tiles(page, "#study-boards .board")
                    assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
                    page.screenshot(path=ROOT / f"arena-{count}.png")
                page.select_option("#study-layout", "legacy")
                page.wait_for_function(
                    "()=>document.querySelectorAll('[data-game-id^=legacy]').length===5 && "
                    "document.querySelector('#study-replay').getAttribute('aria-busy')==='false'"
                )
                page.locator("#study-seek").evaluate(
                    "e=>{e.value='40';e.dispatchEvent(new Event('input'));}"
                )
                for i in range(5):
                    game = pair(EVALUATION / f"legacy-{i}", 0, 0)["game"]
                    ui.same_board(
                        page,
                        f'[data-game-id="legacy-{i}-0"] .tile',
                        decode_game(game, 12000)[40]["board"],
                    )
                    checked += 1
                page.screenshot(path=ROOT / "arena-legacy-8.png")
                catalog = page.request.get(url + "/api/catalog").json()
                high = catalog["high"]
                if high:
                    r = high[0]
                    page.select_option("#study-high", "0")
                    page.wait_for_function(
                        "n=>document.querySelector('#study-seek').value===String(n)",
                        arg=r["step"] - 1,
                    )
                    identity = f"{r['model_id']}-{r['slot']}"
                    game = pair(EVALUATION / r["model_id"], r["slot"], 0)["game"]
                    ui.same_board(
                        page,
                        f'[data-game-id="{identity}"] .tile',
                        decode_game(game, 12000)[r["step"] - 1]["board"],
                    )
                assert not errors, errors
                assert page.request.get(url, headers={"Host": "outside.example"}).status == 403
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
            "paired_four_stages_same_lineage_and_seed": True,
            "fixed_legacy_same_seed": True,
            "high_tile_seek": bool(high),
            "page_errors": errors,
            "new_games_played": 0,
            "host_guard": True,
        },
    )


if __name__ == "__main__":
    main()
