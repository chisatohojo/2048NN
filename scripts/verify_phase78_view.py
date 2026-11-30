"""Inspect both sides of the branch in Chromium, then record fixed saved replays."""

import base64
import hashlib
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
from scripts.phase78_guard import ARTIFACTS, ROOT
from scripts.phase78_run import PARENT, RUN, load_plan
from scripts.phase78_view import study_server


def raw_game(ident):
    generation, slot = map(int, ident[1:].split("-game"))
    directory = PARENT if generation < 100 else RUN
    return pair(game_folder(directory, generation), generation, slot)["game"]


def seek(page, element, step):
    page.locator(element).evaluate(
        """(slider, step) => {
            slider.value = String(step);
            slider.dispatchEvent(new Event('input', {bubbles:true}));
        }""",
        step,
    )


def training(page, url, plan):
    page.goto(url + "/replay?source=live")
    ui.wait_training(page, 8, 0)
    assert page.locator("#generation option").count() == 500
    compared = 0
    for g in (99, 100, 199, 499):
        page.select_option("#generation", str(g))
        ui.wait_training(page, 8, g)
        card = page.locator("#boards .card").first
        raw = raw_game(card.get_attribute("data-game"))
        ui.same_board(page, "#boards .card:first-child .tile", raw["start"]["board"])
        compared += 1
    for count in (1, 4, 8):
        page.select_option("#count", str(count))
        ui.wait_training(page, count, 499)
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
    ui.wait_training(page, 1, 499)
    page.click("#unzoom")
    ui.wait_training(page, 8, 499)
    panel = page.locator("#continuation-lineage")
    panel.get_by_text("第499世代の創始系譜", exact=False).wait_for()
    assert "founder:" in panel.text_content()
    panel.scroll_into_view_if_needed()
    page.screenshot(path=ARTIFACTS / "arena-lineage.png")
    return compared


def independent(page, url):
    page.goto(url + "/independent")
    page.wait_for_selector('[data-game-id="g499-eval00000"]')
    assert page.locator("#study-seed option").count() == 200
    assert page.locator("#study-left option").count() == 6
    page.select_option("#study-left", "99")
    page.select_option("#study-seed", "199")
    for g in (99, 499):
        page.wait_for_selector(f'[data-game-id="g{g:03d}-eval00199"]')
    page.click("#study-last")
    for g in (99, 499):
        row = pair(RUN / "independent" / f"{g:05d}", g, 199)
        ui.same_board(page, f'[data-game-id="{row["id"]}"] .tile', row["game"]["finish"]["board"])
    seek(page, "#study-seek", 48)
    assert ui.equal_tiles(page, "#study-boards .board")
    page.screenshot(path=ARTIFACTS / "arena-independent.png")


def record_check(page, url, high, *, artifacts=ARTIFACTS):
    page.goto(url + "/records")
    page.wait_for_selector("#study-boards .card")
    ident = high["id"]
    option = page.locator("#study-record option").filter(has_text=f"{high['max_tile']:,}")
    values = option.evaluate_all("nodes => nodes.map(o => o.value)")
    assert ident in values
    page.select_option("#study-record", ident)
    card = f'[data-game-id="{ident}"]'
    page.wait_for_selector(card)
    expected = max(0, high["step"] - 1)
    page.wait_for_function(
        "n=>Number(document.querySelector('#study-seek').value)===n", arg=expected
    )
    ui.same_board(page, card + " .tile", high["before"]["board"])
    page.click("#study-next")
    ui.same_board(page, card + " .tile", high["after"]["board"])
    page.screenshot(path=artifacts / "arena-high-tile.png")


def clip(
    browser,
    url,
    name,
    *,
    left=None,
    record=None,
    start=None,
    right=499,
    root=ROOT,
    artifacts=ARTIFACTS,
):
    context = browser.new_context(
        viewport=ui.VIEW,
        record_video_dir=root / "video",
        record_video_size={"width": 1280, "height": 720},
    )
    page = context.new_page()
    try:
        if left is not None:
            page.goto(url + "/independent")
            page.wait_for_selector(f'[data-game-id="g{right:03d}-eval00000"]')
            page.select_option("#study-left", str(left))
            page.wait_for_selector(f'[data-game-id="g{left:03d}-eval00000"]')
        else:
            page.goto(url + "/records")
            page.wait_for_selector("#study-boards .card")
            page.select_option("#study-record", record)
            page.wait_for_selector(f'[data-game-id="{record}"]')
            seek(page, "#study-seek", start)
        page.select_option("#study-speed", "5")
        page.click("#study-play")
        page.wait_for_timeout(12000)
        recording = page.video
    finally:
        context.close()
    raw = Path(recording.path()).read_bytes()
    assert b"V_VP8" in raw[:8192]
    with (artifacts / f"{name}.webm").open("xb") as handle:
        handle.write(raw)
    view = browser.new_page()
    try:
        view.set_content("<video muted></video>")
        metadata = view.evaluate(
            """data => new Promise((resolve,reject) => {
              const v = document.querySelector('video');
              const timer = setTimeout(() => reject(Error('WebM timeout')), 12000);
              v.onerror = () => reject(Error('WebM decoding failed'));
              v.onended = () => {
                clearTimeout(timer);
                resolve({width:v.videoWidth, height:v.videoHeight, seconds:v.duration,
                         frames:v.getVideoPlaybackQuality().totalVideoFrames});
              };
              v.src = 'data:video/webm;base64,' + data;
              v.playbackRate = 4;
              v.play().catch(reject);
            })""",
            base64.b64encode(raw).decode("ascii"),
        )
    finally:
        view.close()
    assert metadata["width"] == 1280 and metadata["height"] == 720
    assert 10 <= metadata["seconds"] <= 20 and metadata["frames"] > 0
    return {**metadata, "verified": True, "codec": "VP8", "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan = load_plan()
    growth = json.loads((ARTIFACTS / "growth.json").read_bytes())
    high = max(growth["high_tile_games"], key=lambda r: r["max_tile"])
    best = growth["score_and_tile_records"]["score"][-1]
    clips = {
        "independent-000-499": {"left": 0},
        "independent-099-499": {"left": 99},
        "historical-score": {"record": best["id"], "start": max(0, best["step"] - 64)},
        "historical-tile": {"record": high["id"], "start": max(0, high["step"] - 24)},
    }
    with study_server(plan, 0) as server, sync_playwright() as playwright:
        thread = Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            try:
                context = browser.new_context(viewport=ui.VIEW)
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                compared = training(page, url, plan)
                independent(page, url)
                record_check(page, url, high)
                context.close()
                assert not errors, errors
                movies = {}
                for label, options in clips.items():
                    try:
                        movies[label] = clip(browser, url, label, **options)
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
            "generations": 500,
            "python_boards_compared": compared + 4,
            "tile_record_game": high["id"],
            "tile_frame": high["step"],
            "comparison_seed": str(plan["independent_seeds"][plan["video_seed_slot"]]),
            "videos": movies,
            "read_only_http": True,
        },
    )


if __name__ == "__main__":
    main()
