"""Verify the Phase 7.13 archive in headless Chromium."""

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
from scripts.phase713_run import ARTIFACTS, ROOT, RUN, registered
from scripts.phase713_view import archive_server


def evaluation(page, url, cap):
    page.goto(url + "/independent")
    page.wait_for_selector("#study-count")
    assert page.locator("#study-left option").count() == 6
    assert page.locator("#study-seed option").count() == 200
    seen = 0
    for count in (1, 4, 8):
        page.select_option("#study-count", str(count))
        page.wait_for_selector(f'#study-boards[data-mode="{count}"] .card')
        ids = page.locator("#study-boards .card").evaluate_all(
            "cards => cards.map(card => card.dataset.gameId)"
        )
        assert len(set(ids)) == count
        page.locator("#study-seek").evaluate(
            "(slider) => { slider.value = '40'; slider.dispatchEvent(new Event('input')); }"
        )
        for i, identity in enumerate(ids):
            condition, slot = identity.rsplit("-", 1)
            assert int(slot) == (0 if i < 6 else 1)
            game = pair(RUN / "evaluation" / condition, int(slot), 0)["game"]
            frame = decode_game(game, cap)[min(40, game["step_count"])]
            ui.same_board(page, f'[data-game-id="{identity}"] .tile', frame["board"])
            seen += 1
        assert ui.equal_tiles(page, "#study-boards .board")
        assert ui.viewport_fits(page, "#study-boards .card, #study-boards .tile")
        page.screenshot(path=ARTIFACTS / f"arena-{count}.png")
    return seen


def training(page, url, data, cap):
    page.goto(url + "/training")
    page.wait_for_selector('[data-game-id="phase713-depth2-a-train-0"]')
    page.select_option("#study-training-pair", "c")
    assert page.select_option("#study-training-game", label="#1000") == ["999"]
    for depth in (1, 2):
        name = f"phase713-depth{depth}-c"
        page.wait_for_selector(f'[data-game-id="{name}-train-999"]')
        checkpoint, offset = data["training"][name]["training_index"][999]
        game = pair(RUN / name / "checkpoints", checkpoint, 0)["games"][offset]["game"]
        expected = decode_game(game, cap)[0]["board"]
        ui.same_board(page, f'[data-game-id="{name}-train-999"] .tile', expected)
    assert "epsilon-greedy" in page.locator("#study-note").inner_text()
    page.click("#study-next")
    assert page.locator("#study-seek").input_value() == "1"
    page.screenshot(path=ARTIFACTS / "arena-training.png")

    page.goto(url + "/records")
    page.wait_for_selector("#study-record")
    if pointer := next(
        (p for record in data["evaluation"].values() for p in record["high_tiles"]), None
    ):
        name, slot = pointer["condition"], pointer["slot"]
        key = f"{name}-eval-high-{slot}"
        page.select_option("#study-record", key)
        page.wait_for_selector(f'[data-game-id="{key}"]')
        game = pair(RUN / "evaluation" / name, slot, 0)["game"]
        reached = next(r["step"] for r in game["milestones"] if r["tile"] == game["max_tile"])
        ui.same_board(page, "#study-boards .tile", decode_game(game, cap)[reached - 1]["board"])
        assert page.locator("#study-seek").input_value() == str(reached - 1)
        page.screenshot(path=ARTIFACTS / "arena-high.png")
        return game["max_tile"]
    return None


def video(browser, url, slot):
    context = browser.new_context(
        viewport=ui.VIEW,
        record_video_dir=ROOT / "video",
        record_video_size={"width": 1280, "height": 720},
    )
    page = context.new_page()
    try:
        page.goto(url + "/independent")
        page.select_option("#study-seed", str(slot))
        for depth in (1, 2):
            page.wait_for_selector(f'[data-game-id="phase713-depth{depth}-a-{slot:04d}"]')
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
    with (ARTIFACTS / "depth-comparison.webm").open("xb") as file:
        file.write(raw)
    return {**evidence, "verified": True, "codec": "VP8", "seed_slot": slot}


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan, _ = registered()
    data = json.loads((ARTIFACTS / "results.json").read_bytes())
    with archive_server(plan, 0) as http, sync_playwright() as playwright:
        thread = Thread(target=http.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}"
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            try:
                page = browser.new_page(viewport=ui.VIEW)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                boards = evaluation(page, url, plan["step_cap"])
                high = training(page, url, data, plan["step_cap"])
                assert not errors, errors
                try:
                    clip = video(browser, url, plan["video_seed_slot"])
                except (OSError, Error, AssertionError) as exc:
                    clip = {"verified": False, "error": str(exc)}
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
                raise AssertionError("Archive accepted a write")
        finally:
            http.shutdown()
            thread.join()
    write_json(
        ARTIFACTS / "browser.json",
        {
            "viewport": ui.VIEW,
            "modes": [1, 4, 8],
            "evaluation_conditions": 6,
            "seeds": 200,
            "eval_boards_compared": boards,
            "training_boards_compared": 2,
            "high_tile_verified": high,
            "read_only": True,
            "video": clip,
        },
    )


if __name__ == "__main__":
    main()
