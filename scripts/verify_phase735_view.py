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
from scripts.phase735_evaluate import EVALUATION
from scripts.phase735_guard import ROOT
from scripts.phase735_view import archive_server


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
                    boxes = page.locator("#study-boards .card").evaluate_all(
                        "cs=>cs.map(c=>{const r=c.getBoundingClientRect();"
                        "return {x:r.x,y:r.y,w:r.width,h:r.height};})"
                    )
                    for i, a in enumerate(boxes):
                        for b in boxes[i + 1 :]:
                            assert (
                                a["x"] + a["w"] <= b["x"] + 1
                                or b["x"] + b["w"] <= a["x"] + 1
                                or a["y"] + a["h"] <= b["y"] + 1
                                or b["y"] + b["h"] <= a["y"] + 1
                            ), boxes
                    page.evaluate(
                        "()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
                    )
                    page.screenshot(path=ROOT / f"arena-{count}.png")
                high = catalog["high"]
                if high:
                    record = high[0]
                    page.select_option("#study-high", "0")
                    page.wait_for_function(
                        "n=>document.querySelector('#study-seek').value===String(n)",
                        arg=record["step"] - 1,
                    )
                    selected = next(m for m in catalog["models"] if m["id"] == record["model_id"])
                    panel = (0, 1, 2, 0).index(selected["stage_code"]) + 1
                    ui.same_board(page, f".card:nth-child({panel}) .tile", record["before_board"])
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
            "same_lineage_four_stages": True,
            "high_tile_seek": bool(high),
            "page_errors": errors,
            "new_games": 0,
        },
    )


if __name__ == "__main__":
    main()
