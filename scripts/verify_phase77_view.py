"""Verify the three capped archives and record matched held-out replay clips."""

import base64
import hashlib
import os
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import Error, sync_playwright

from learning_2048.gen2.live_archive import pair
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase76_run import load_plan as load_control
from scripts.phase77_run import ARTIFACTS, ROOT, RUN_IDS, RUNS, load_plan
from scripts.phase77_view import study_server


def independent(page, url, root, out):
    page.goto(url + "/independent")
    page.wait_for_selector('[data-game-id="control-eval00000"]')
    page.wait_for_selector('[data-game-id="capped-eval00000"]')
    assert page.locator("#study-seed option").count() == 200
    assert page.locator("#study-left option").count() == 3
    assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
    page.select_option("#study-seed", "199")
    for role in ("control", "capped"):
        page.wait_for_selector(f'[data-game-id="{role}-eval00199"]')
    page.click("#study-last")
    for index, role in enumerate(("control", "capped"), 1):
        row = pair(root / "independent" / role, index, 199)
        selector = f'[data-game-id="{row["id"]}"]'
        ui.same_board(page, selector + " .tile", row["game"]["finish"]["board"])
        assert page.locator(selector + ".finished").count() == 1
    page.click("#study-first")
    page.locator("#study-seek").evaluate(
        """slider => {
            slider.value = '48';
            slider.dispatchEvent(new Event('input', {bubbles:true}));
        }"""
    )
    assert ui.equal_tiles(page, "#study-boards .board")
    page.screenshot(path=out / "arena-independent.png")
    page.select_option("#study-left", "initial")
    page.wait_for_selector('[data-game-id="initial-eval00199"]')
    assert page.locator("#study-error").is_hidden()


def record_clip(browser, url, out):
    context = browser.new_context(
        viewport=ui.VIEW,
        record_video_dir=ROOT / "video",
        record_video_size={"width": 1280, "height": 720},
    )
    page = context.new_page()
    try:
        page.goto(url + "/independent")
        page.wait_for_selector('[data-game-id="control-eval00000"]')
        page.wait_for_selector('[data-game-id="capped-eval00000"]')
        page.select_option("#study-speed", "5")
        page.click("#study-play")
        page.wait_for_function("Number(document.querySelector('#study-seek').value) > 3")
        page.wait_for_timeout(12000)
        video = page.video
    finally:
        context.close()
    raw = Path(video.path()).read_bytes()
    assert b"V_VP8" in raw[:8192]
    with (out / "independent-replay.webm").open("xb") as handle:
        handle.write(raw)
    page = browser.new_page()
    try:
        page.set_content("<video muted></video>")
        metadata = page.evaluate(
            """data => new Promise((resolve, reject) => {
                const video = document.querySelector('video');
                const limit = setTimeout(() => reject(Error('WebM playback timeout')), 12000);
                video.onerror = () => reject(Error('WebM decoding failed'));
                video.onended = () => {
                    clearTimeout(limit);
                    resolve({width:video.videoWidth, height:video.videoHeight,
                        seconds:video.duration, frames:video.getVideoPlaybackQuality()
                        .totalVideoFrames});
                };
                video.src = 'data:video/webm;base64,' + data;
                video.playbackRate = 4;
                video.play().catch(reject);
            })""",
            base64.b64encode(raw).decode("ascii"),
        )
    finally:
        page.close()
    assert metadata["width"] == 1280 and metadata["height"] == 720
    assert 10 <= metadata["seconds"] <= 20 and metadata["frames"] > 0
    return {
        **metadata,
        "generated": True,
        "verified": True,
        "codec": "VP8",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }


def verify(playwright, key, plan, control):
    root, out = RUNS / key, ARTIFACTS / key
    with (
        patch.multiple(ui, RUN=root, ARTIFACTS=out),
        study_server(key, plan, control, 0) as server,
    ):
        before = ui.inventory()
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
                training = ui.check_training(page, url)
                panel = page.locator("#founder-comparison")
                panel.get_by_text("最大系譜占有率", exact=True).wait_for()
                assert "第99世代" in panel.text_content() and "founder:" in panel.text_content()
                panel.scroll_into_view_if_needed()
                page.screenshot(path=out / "arena-founders.png")
                independent(page, url, root, out)
                records = ui.check_records(page, url)
                assert not errors, errors
                context.close()
                try:
                    assert plan["video_seed_slot"] == 0
                    clip = record_clip(browser, url, out)
                except (AssertionError, Error, OSError) as failure:
                    clip = {"generated": False, "error": str(failure)}
            finally:
                browser.close()
            try:
                urlopen(Request(url + "/api/control", method="POST"), timeout=5)
            except HTTPError as error:
                assert error.code == 405
                error.close()
            else:
                raise AssertionError("Archive accepts write requests")
        finally:
            server.shutdown()
            thread.join()
        assert before == ui.inventory()
    return {
        **training,
        "viewport": ui.VIEW,
        "founders_panel": True,
        "independent_final_boards_compared": 2,
        "historical_record_games": records,
        "video_seed": str(plan["independent_seeds"][0]),
        "video": clip,
        "archive_inventory_unchanged": True,
        "read_only_http": True,
    }


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan, control = load_plan(), load_control()
    with sync_playwright() as playwright:
        for key in RUN_IDS:
            print(f"Chromium check {key}", flush=True)
            result = verify(playwright, key, plan, control)
            write_json(ARTIFACTS / key / "browser.json", result)


if __name__ == "__main__":
    main()
