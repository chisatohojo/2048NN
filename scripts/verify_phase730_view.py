"""Validate same-seed comparison panels and high-tile seeks against saved frames."""
# ruff: noqa: E501 -- exact CSS selectors.

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase730_guard import ROOT
from scripts.phase730_study import EVALUATION
from scripts.phase730_view import archive_server


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    checked = 0
    errors = []
    with archive_server(0) as http, sync_playwright() as pw:
        worker = Thread(target=http.serve_forever)
        worker.start()
        try:
            browser = pw.chromium.launch(headless=True, args=["--disable-background-networking"])
            try:
                page = browser.new_page(viewport=ui.VIEW)
                page.on("pageerror", lambda e: errors.append(str(e)))
                url = f"http://127.0.0.1:{http.server_port}"
                page.goto(url)
                page.wait_for_selector("#study-seed option", state="attached")
                assert page.locator("#study-seed option").count() == 200
                catalog = page.request.get(url + "/api/catalog").json()
                assert len(catalog["models"]) == 9
                for count in (1, 4, 8):
                    page.select_option("#study-count", str(count))
                    page.wait_for_function(
                        "n=>document.querySelector('#study-boards').dataset.mode===String(n)&&"
                        "document.querySelectorAll('#study-boards .card').length===n&&"
                        "document.querySelector('#study-replay').getAttribute('aria-busy')==='false'",
                        arg=count,
                    )
                    page.locator("#study-seek").evaluate(
                        "e=>{e.value='40';e.dispatchEvent(new Event('input'));}"
                    )
                    identities = page.locator("#study-boards .card").evaluate_all(
                        "cs=>cs.map(c=>c.dataset.gameId)"
                    )
                    seeds = []
                    for identity in dict.fromkeys(identities):
                        name, slot = identity.rsplit("-", 1)
                        game = pair(EVALUATION / name, int(slot), 0)["game"]
                        seeds.append(game["seed"])
                        ui.same_board(
                            page,
                            f'[data-game-id="{identity}"]:nth-child({identities.index(identity) + 1}) .tile',
                            decode_game(game, 12000)[min(40, game["step_count"])]["board"],
                        )
                        checked += 1
                    assert len(set(seeds)) == 1
                    if count == 4:
                        assert {
                            m["arm"] for m in catalog["models"] if f"{m['id']}-0" in identities
                        } == {"D", "A", "B"}
                    page.screenshot(path=ROOT / f"arena-{count}.png")
                high = catalog["high"]
                if high:
                    record = high[0]
                    page.select_option("#study-high", "0")
                    page.wait_for_function(
                        "n=>document.querySelector('#study-seek').value===String(n)",
                        arg=record["step"] - 1,
                    )
                    ui.same_board(
                        page,
                        f'[data-game-id="{record["model_id"]}-{record["slot"]}"]:nth-child({1 + ("D", "A", "B").index(next(m["arm"] for m in catalog["models"] if m["id"] == record["model_id"]))}) .tile',
                        record["before_board"],
                    )
                assert not errors, errors
            finally:
                browser.close()
        finally:
            http.shutdown()
            worker.join()
    write_json(
        ROOT / "view-audit.json",
        {
            "models": 9,
            "modes": [1, 4, 8],
            "saved_boards_checked": checked,
            "same_seed": True,
            "same_lineage_D_A_B": True,
            "high_tile_seek": bool(high),
            "page_errors": errors,
            "new_games": 0,
        },
    )


if __name__ == "__main__":
    main()
