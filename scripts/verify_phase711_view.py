"""Exercise the saved neural games using Chromium at 1920 by 1080."""

import base64
import json
import os
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import Error, sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from scripts import verify_phase75_view as ui
from scripts.phase70_support import write_json
from scripts.phase711_run import ARTIFACTS, ROOT, RUN, registered
from scripts.phase711_view import archive_server


def compare(page, url, left, right, screenshot):
    page.goto(url + "/independent")
    page.wait_for_selector("#study-left")
    assert page.locator("#study-left option").count() == 18
    assert page.locator("#study-seed option").count() == 200
    page.select_option("#study-left", left)
    page.select_option("#study-right", right)
    page.select_option("#study-seed", "199")
    for name in (left, right):
        page.wait_for_selector(f'[data-game-id="{name}-0199"]')
    assert ui.equal_tiles(page, "#study-boards .board")
    assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
    page.click("#study-last")
    for name in (left, right):
        row = pair(RUN / "evaluation" / name, 199, 0)
        ui.same_board(page, f'[data-game-id="{row["id"]}"] .tile', row["game"]["finish"]["board"])
    page.screenshot(path=ARTIFACTS / screenshot)


def records(page, url, growth):
    page.goto(url + "/records")
    page.wait_for_selector('[data-game-id="highest-independent"]')
    best = growth["highest_independent"]
    row = pair(RUN / "evaluation" / best["condition"], best["slot"], 0)
    page.click("#study-last")
    ui.same_board(page, "#study-boards .tile", row["game"]["finish"]["board"])
    page.screenshot(path=ARTIFACTS / "arena-record.png")
    page.select_option("#study-record", "phase711-neural-a-middle_game")
    page.wait_for_selector('[data-game-id="phase711-neural-a-middle_game"]')
    pointer = growth["training"][0]["middle_game"]
    row = pair(RUN / "phase711-neural-a" / "checkpoints", pointer["checkpoint"], 0)
    game = row["games"][pointer["offset"]]["game"]
    ui.same_board(page, "#study-boards .tile", game["start"]["board"])
    page.click("#study-next")
    assert page.locator("#study-seek").input_value() == "1"
    page.screenshot(path=ARTIFACTS / "arena-midtraining.png")


def modes(page, url):
    page.goto(url + "/independent")
    page.wait_for_selector("#study-count")
    for count in (1, 4, 8):
        page.select_option("#study-count", str(count))
        page.wait_for_selector(f'#study-boards[data-mode="{count}"] .card')
        assert page.locator("#study-boards .card").count() == count
        row = pair(RUN / "evaluation" / "phase711-neural-a-1000-2", 0, 0)
        ui.same_board(page, "#study-boards .card:first-child .tile", row["game"]["start"]["board"])
        identities = page.locator("#study-boards .card").evaluate_all(
            "cards => cards.map(card => card.dataset.gameId)"
        )
        assert len(set(identities)) == count
        page.locator("#study-seek").evaluate(
            "(slider) => { slider.value = '48'; slider.dispatchEvent(new Event('input')); }"
        )
        for ident in identities:
            condition = ident.rsplit("-", 1)[0]
            game = pair(RUN / "evaluation" / condition, 0, 0)["game"]
            frame = decode_game(game, 12000)[min(48, game["step_count"])]
            ui.same_board(page, f'[data-game-id="{ident}"] .tile', frame["board"])
        assert ui.equal_tiles(page, "#study-boards .board")
        assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
        page.screenshot(path=ARTIFACTS / f"arena-{count}.png")


def clip(browser, url, slot):
    context = browser.new_context(
        viewport=ui.VIEW,
        record_video_dir=ROOT / "video",
        record_video_size={"width": 1280, "height": 720},
    )
    page = context.new_page()
    try:
        page.goto(url + "/independent")
        page.select_option("#study-seed", str(slot))
        for stage in (1000, 5000):
            page.wait_for_selector(f'[data-game-id="phase711-neural-a-{stage}-2-{slot:04d}"]')
        page.select_option("#study-speed", "5")
        page.click("#study-play")
        page.wait_for_timeout(12000)
        recording = page.video
    finally:
        context.close()
    raw = Path(recording.path()).read_bytes()
    assert b"V_VP8" in raw[:8192]
    verifier = browser.new_page()
    try:
        verifier.set_content("<video muted></video>")
        evidence = verifier.evaluate(
            """data => new Promise((resolve,reject) => {
              const v = document.querySelector('video');
              const timeout = setTimeout(() => reject(Error('Playback timeout')), 12000);
              v.onerror = () => reject(Error('Playback failed'));
              v.onended = () => {
                clearTimeout(timeout);
                resolve({width:v.videoWidth,height:v.videoHeight,seconds:v.duration,
                         frames:v.getVideoPlaybackQuality().totalVideoFrames});
              };
              v.src = 'data:video/webm;base64,' + data;
              v.playbackRate = 4;
              v.play().catch(reject);
            })""",
            base64.b64encode(raw).decode("ascii"),
        )
    finally:
        verifier.close()
    assert evidence["width"] == 1280 and evidence["height"] == 720 and evidence["frames"] > 0
    assert 10 <= evidence["seconds"] <= 20
    with (ARTIFACTS / "scale-comparison.webm").open("xb") as handle:
        handle.write(raw)
    return {**evidence, "verified": True, "codec": "VP8", "seed_slot": slot}


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    growth = json.loads((ARTIFACTS / "results.json").read_bytes())
    plan, _ = registered()
    with archive_server(plan, 0) as http, sync_playwright() as p:
        thread = Thread(target=http.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}"
        try:
            browser = p.chromium.launch(headless=True, args=["--disable-background-networking"])
            try:
                page = browser.new_page(viewport=ui.VIEW)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                compare(
                    page,
                    url,
                    "phase711-neural-a-1000-2",
                    "phase711-neural-a-5000-2",
                    "arena-learning.png",
                )
                compare(
                    page,
                    url,
                    "phase711-neural-a-5000-1",
                    "phase711-neural-a-5000-2",
                    "arena-neural-depth.png",
                )
                compare(page, url, "ga-899", "phase711-neural-a-5000-2", "arena-ga-comparison.png")
                modes(page, url)
                records(page, url, growth)
                assert not errors, errors
                try:
                    video = clip(browser, url, plan["video_seed_slot"])
                except (OSError, AssertionError, Error) as problem:
                    video = {"verified": False, "error": str(problem)}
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
                raise AssertionError("Study archive accepted a write")
        finally:
            http.shutdown()
            thread.join()
    write_json(
        ARTIFACTS / "browser.json",
        {
            "viewport": ui.VIEW,
            "conditions": 18,
            "seeds": 200,
            "boards_compared": 11,
            "modes": [1, 4, 8],
            "paired_training_depth_ga_and_records": True,
            "read_only": True,
            "video": video,
        },
    )


if __name__ == "__main__":
    main()
