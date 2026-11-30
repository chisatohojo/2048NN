"""Inspect both archive boundaries in Chromium, then record fixed saved replays."""

import json
import os
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import Error, sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.sweep_archive import game_folder
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase79_guard import ARTIFACTS, ROOT
from scripts.phase79_run import RUN, archive_for, load_plan
from scripts.phase79_view import study_server
from scripts.verify_phase78_view import clip, record_check, seek


def raw_game(ident):
    generation, slot = map(int, ident[1:].split("-game"))
    directory = archive_for(generation)
    return pair(game_folder(directory, generation), generation, slot)["game"]


def training(page, url, plan, last):
    page.goto(url + "/replay?source=live")
    ui.wait_training(page, 8, 0)
    assert page.locator("#generation option").count() == last + 1
    compared = 0
    generations = dict.fromkeys((99, 100, 499, 500, last))
    for g in (g for g in generations if g <= last):
        page.select_option("#generation", str(g))
        ui.wait_training(page, 8, g)
        card = page.locator("#boards .card").first
        raw = raw_game(card.get_attribute("data-game"))
        ui.same_board(page, "#boards .card:first-child .tile", raw["start"]["board"])
        compared += 1
    for count in (1, 4, 8):
        page.select_option("#count", str(count))
        ui.wait_training(page, count, last)
        assert ui.viewport_fits(page, "#boards .card, #boards .tile")
        seek(page, "#seek", 48)
        for card in page.locator("#boards .card").all():
            ident = card.get_attribute("data-game")
            game = raw_game(ident)
            expected = decode_game(game, plan["step_cap"])[min(48, game["step_count"])]
            ui.same_board(page, f'[data-game="{ident}"] .tile', expected["board"])
            compared += 1
        page.screenshot(path=ARTIFACTS / f"arena-{count}.png")
    page.locator("#boards .board-button").first.click()
    ui.wait_training(page, 1, last)
    page.click("#unzoom")
    ui.wait_training(page, 8, last)
    panel = page.locator("#continuation-lineage")
    panel.get_by_text(
        f"\u7b2c{last}\u4e16\u4ee3\u306e\u5275\u59cb\u7cfb\u8b5c", exact=False
    ).wait_for()
    assert "founder:" in panel.text_content()
    assert archive_for(last).name in panel.text_content()
    panel.scroll_into_view_if_needed()
    page.screenshot(path=ARTIFACTS / "arena-lineage.png")
    return compared


def independent(page, url):
    page.goto(url + "/independent")
    page.wait_for_selector('[data-game-id="g899-eval00000"]')
    assert page.locator("#study-seed option").count() == 200
    assert page.locator("#study-left option").count() == 8
    page.select_option("#study-left", "499")
    page.select_option("#study-seed", "199")
    for g in (499, 899):
        page.wait_for_selector(f'[data-game-id="g{g:03d}-eval00199"]')
    page.click("#study-last")
    for g in (499, 899):
        row = pair(RUN / "independent" / f"{g:05d}", g, 199)
        ui.same_board(page, f'[data-game-id="{row["id"]}"] .tile', row["game"]["finish"]["board"])
    seek(page, "#study-seek", 48)
    assert ui.equal_tiles(page, "#study-boards .board")
    page.screenshot(path=ARTIFACTS / "arena-independent.png")


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan = load_plan()
    growth = json.loads((ARTIFACTS / "growth.json").read_bytes())
    high = max(growth["high_tile_games"], key=lambda r: r["max_tile"])
    best = growth["score_and_tile_records"]["score"][-1]
    last = growth["last_verified_generation"]
    clips = {
        "independent-000-899": {"left": 0},
        "independent-499-899": {"left": 499},
        "historical-score": {"record": best["id"], "start": max(0, best["step"] - 64)},
        "historical-tile": {"record": high["id"], "start": max(0, high["step"] - 24)},
    }
    with study_server(plan, 0) as server, sync_playwright() as playwright:
        thread = Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url + "/growth-chart", timeout=5) as response:
                assert response.headers.get_content_type() == "image/png"
                assert response.read(8) == b"\x89PNG\r\n\x1a\n"
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            try:
                context = browser.new_context(viewport=ui.VIEW)
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                compared = training(page, url, plan, last)
                complete = last == 899 and (ARTIFACTS / "independent.json").exists()
                if complete:
                    independent(page, url)
                record_check(page, url, high, artifacts=ARTIFACTS)
                context.close()
                assert not errors, errors
                movies = {}
                for label, options in clips.items() if complete else ():
                    try:
                        movies[label] = clip(
                            browser,
                            url,
                            label,
                            right=899,
                            root=ROOT,
                            artifacts=ARTIFACTS,
                            **options,
                        )
                    except (OSError, AssertionError, Error) as problem:
                        movies[label] = {"verified": False, "error": str(problem)}
            finally:
                browser.close()
            try:
                urlopen(Request(url + "/api/control", method="POST"), timeout=5)
            except HTTPError as error:
                assert error.code == 405
                error.close()
            else:
                raise AssertionError("Archive permits write requests")
        finally:
            server.shutdown()
            thread.join()
    write_json(
        ARTIFACTS / "browser.json",
        {
            "viewport": ui.VIEW,
            "generations": last + 1,
            "archive_boundaries": [99, 100, 499, 500],
            "python_boards_compared": compared + 2 + 2 * complete,
            "tile_record_game": high["id"],
            "tile_frame": high["step"],
            "comparison_seed": str(plan["independent_seeds"][plan["video_seed_slot"]]),
            "videos": movies,
            "read_only_http": True,
        },
    )


if __name__ == "__main__":
    main()
