"""Check saved training replays in the shared Chromium arena without playing games."""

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
from scripts.phase720_config import ROOT, STUDY, read, registered
from scripts.phase720_view import archive_server


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan, _ = registered()
    data = read(ROOT / "results.json")
    with archive_server(plan, 0) as http, sync_playwright() as playwright:
        thread = Thread(target=http.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}"
        errors = []
        checked = 0
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            try:
                page = browser.new_page(viewport=ui.VIEW)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url + "/training")
                page.wait_for_selector("#study-game option", state="attached")
                assert page.locator("#study-lineage option").count() == 3
                assert page.locator("#study-game option").count() == 3000
                for count in (1, 4, 8):
                    page.select_option("#study-count", str(count))
                    page.wait_for_selector(f'#study-boards[data-mode="{count}"]')
                    page.locator("#study-seek").evaluate(
                        "e=>{e.value='40';e.dispatchEvent(new Event('input'));}"
                    )
                    ids = page.locator("#study-boards .card").evaluate_all(
                        "cards=>cards.map(c=>c.dataset.gameId)"
                    )
                    assert len(ids) == count
                    for identity in ids:
                        name, slot_ = identity.rsplit("-train-", 1)
                        slot = int(slot_)
                        checkpoint, offset = data["training"][name]["training_index"][slot]
                        game = pair(STUDY / name / "checkpoints", checkpoint, 0)["games"][offset][
                            "game"
                        ]
                        frame = decode_game(game, plan["step_cap"])[min(40, game["step_count"])]
                        ui.same_board(page, f'[data-game-id="{identity}"] .tile', frame["board"])
                        checked += 1
                    assert ui.equal_tiles(page, "#study-boards .board")
                    assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
                    page.screenshot(path=ROOT / f"arena-{count}.png")
                page.select_option("#study-lineage", "phase720-local-c")
                page.select_option("#study-mode", "late")
                page.wait_for_selector('#study-game option[value="2000"]', state="attached")
                assert page.locator("#study-game option").count() == 1000
                for mode in ("middle", "early", "best", "high"):
                    page.select_option("#study-mode", mode)
                    page.wait_for_timeout(100)
                    assert page.locator("#study-game option").count() > 0
                assert not errors, errors
            finally:
                browser.close()
            for path in ("/growth-games", "/growth-cpu"):
                with urlopen(url + path, timeout=10) as response:
                    assert response.read(8) == b"\x89PNG\r\n\x1a\n"
            try:
                urlopen(Request(url + "/training", headers={"Host": "outside.example"}), timeout=5)
            except HTTPError as exc:
                assert exc.code == 403
            else:
                raise AssertionError("Invalid Host accepted")
        finally:
            http.shutdown()
            thread.join(timeout=15)
    write_json(
        ROOT / "view-audit.json",
        {
            "checked_saved_boards": checked,
            "modes": [1, 4, 8],
            "new_games_played": 0,
            "independent_evaluation_games": 0,
            "page_errors": errors,
            "host_guard": True,
            "training_stage_filters": True,
        },
    )


if __name__ == "__main__":
    main()
