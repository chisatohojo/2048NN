"""Verify the completed Phase 7.5 archive in Chromium and record a short replay."""

import base64
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import median
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import Error, sync_playwright

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.sweep_archive import game_folder
from scripts.phase70_support import write_json
from scripts.phase75_run import ARTIFACTS, RUN, champions, load_plan
from scripts.phase75_view import study_server

VIEW = {"width": 1920, "height": 1080}


def inventory():
    digest = hashlib.sha256()
    for path in sorted(p for p in RUN.rglob("*") if p.is_file()):
        stat = path.stat()
        relative = path.relative_to(RUN).as_posix()
        digest.update(f"{relative}\t{stat.st_size}\t{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def load(url):
    with urlopen(url, timeout=15) as response:
        return json.load(response)


def same_board(page, selector, raw):
    observed = page.locator(selector).evaluate_all(
        "(tiles) => tiles.map(tile => Number(tile.dataset.value))"
    )
    assert observed == raw


def wait_training(page, count, generation):
    page.wait_for_function(
        """([count, prefix]) => {
            const cards = [...document.querySelectorAll('#boards .card')];
            return cards.length === count &&
                cards.every(card => card.dataset.game.startsWith(prefix));
        }""",
        arg=[count, f"g{generation:03d}-"],
    )


def viewport_fits(page, selector):
    return page.evaluate(
        """selector => document.documentElement.scrollWidth <= innerWidth &&
            [...document.querySelectorAll(selector)].every(node => {
                const r = node.getBoundingClientRect();
                return node.scrollWidth <= node.clientWidth + 1 && r.right <= innerWidth &&
                    r.left >= 0 && r.bottom <= innerHeight;
            })""",
        selector,
    )


def equal_tiles(page, selector):
    return page.evaluate(
        """selector => [...document.querySelectorAll(selector)].every(board => {
            const heights = [...board.children].map(tile => tile.getBoundingClientRect().height);
            return Math.max(...heights) - Math.min(...heights) <= 1;
        })""",
        selector,
    )


def check_training(page, url):
    page.goto(url + "/replay?source=live")
    wait_training(page, 8, 0)
    assert page.locator("#generation option").count() == 100
    assert page.locator("#charts .chart").first.locator("button").count() == 100
    timings = []
    for g in (24, 49, 74, 99):
        started = time.perf_counter()
        page.select_option("#generation", str(g))
        wait_training(page, 8, g)
        timings.append((time.perf_counter() - started) * 1000)
    board_count = 0
    progressed_count = 0
    first_data = None
    plan = load_plan()
    for count in (8, 4, 1):
        page.select_option("#count", str(count))
        wait_training(page, count, 99)
        assert viewport_fits(page, "#boards .card, #boards .tile, #boards .card-meta")
        saved_games = []
        for i, card in enumerate(page.locator("#boards .card").all()):
            ident = card.get_attribute("data-game")
            slot = int(ident.split("game")[1])
            saved = pair(game_folder(RUN, 99), 99, slot)["game"]
            same_board(page, f"#boards .card:nth-child({i + 1}) .tile", saved["start"]["board"])
            board_count += 1
            first_data = saved if count == 1 else first_data
            saved_games.append(saved)
        page.locator("#seek").evaluate(
            """control => {
                control.value = '48';
                control.dispatchEvent(new Event('input', {bubbles: true}));
            }"""
        )
        for i, saved in enumerate(saved_games):
            frame = decode_game(saved, plan["step_cap"])[min(48, saved["step_count"])]
            same_board(page, f"#boards .card:nth-child({i + 1}) .tile", frame["board"])
            progressed_count += 1
        assert equal_tiles(page, "#boards .board")
        page.screenshot(path=ARTIFACTS / f"arena-{count}.png")
    page.click("#last")
    same_board(page, "#boards .card .tile", first_data["finish"]["board"])
    assert page.locator("#boards .card.finished").count() == 1
    page.click("#back")
    page.click("#first")
    same_board(page, "#boards .card .tile", first_data["start"]["board"])
    page.select_option("#count", "8")
    wait_training(page, 8, 99)
    page.locator("#boards .board-button").first.click()
    wait_training(page, 1, 99)
    page.click("#unzoom")
    wait_training(page, 8, 99)
    page.select_option("#compare", "0")
    page.wait_for_selector('#boards[data-mode="compare"] .card:nth-child(2)')
    assert page.locator("#boards .card").nth(1).get_attribute("data-game").startswith("g000-")
    assert viewport_fits(page, "#boards .card")
    assert page.locator("#seed-note").is_visible() and page.locator("#error").is_hidden()
    page.locator(".progress").scroll_into_view_if_needed()
    page.screenshot(path=ARTIFACTS / "arena-growth.png")
    return {
        "generations_available": 100,
        "training_initial_boards_compared": board_count,
        "training_progressed_boards_compared": progressed_count,
        "training_final_boards_compared": 1,
        "training_zoom_and_restore": True,
        "generation_comparison": [99, 0],
        "median_switch_to_eight_boards_ms": median(timings),
    }


def check_independent(page, url, plan):
    selection, _ = champions(RUN, plan)
    page.goto(url + "/independent")
    page.wait_for_selector('[data-game-id="g099-eval00000"]')
    assert page.locator("#study-seed option").count() == 200
    assert page.locator("#study-left option").count() == 5
    assert viewport_fits(page, "#study-boards .card, #study-boards .tile")
    page.select_option("#study-seed", "199")
    for generation in (0, 99):
        page.wait_for_selector(f'[data-game-id="g{generation:03d}-eval00199"]')
    page.click("#study-last")
    for generation in (0, 99):
        row = pair(RUN / "independent" / f"{generation:05d}", generation, 199)
        selector = f'[data-game-id="{row["id"]}"]'
        same_board(page, selector + " .tile", row["game"]["finish"]["board"])
        assert page.locator(selector + ".finished").count() == 1
    page.click("#study-first")
    page.select_option("#study-speed", "10")
    page.click("#study-play")
    page.wait_for_function("Number(document.querySelector('#study-seek').value) > 3")
    page.click("#study-play")
    page.locator("#study-seek").evaluate(
        """control => {
            control.value = '48';
            control.dispatchEvent(new Event('input', {bubbles: true}));
        }"""
    )
    assert equal_tiles(page, "#study-boards .board")
    page.screenshot(path=ARTIFACTS / "arena-independent.png")
    page.select_option("#study-right", "49")
    page.wait_for_selector('[data-game-id="g049-eval00199"]')
    assert page.locator("#study-error").is_hidden()
    catalog = load(url + "/api/independent/catalog")
    assert catalog["champions"] == selection["champions"]
    assert catalog["seeds"][199] == str(plan["independent_seeds"][199])
    return {
        "independent_seed_choices": len(catalog["seeds"]),
        "independent_final_boards_compared": 2,
        "playback_and_seed_switch_verified": True,
        "independent_champion_switch_verified": True,
    }


def check_records(page, url):
    page.goto(url + "/records")
    page.wait_for_selector("#study-boards .card")
    records = load(url + "/api/study/records")
    records_checked = []
    for group in ("score", "tile"):
        record = records[group][-1]
        page.select_option("#study-record", record["id"])
        card = f'[data-game-id="{record["id"]}"]'
        page.wait_for_selector(card)
        page.click("#study-last")
        g, slot = record["generation"], int(record["id"].split("game")[1])
        raw = pair(game_folder(RUN, g), g, slot)["game"]
        same_board(page, card + " .tile", raw["finish"]["board"])
        records_checked.append(record["id"])
    return records_checked


def record_video(browser, url):
    context = browser.new_context(
        viewport=VIEW,
        record_video_dir=RUN.parent.parent / "video",
        record_video_size={"width": 1280, "height": 720},
    )
    page = context.new_page()
    page.goto(url + "/independent")
    page.wait_for_selector('[data-game-id="g099-eval00000"]')
    page.select_option("#study-speed", "5")
    page.click("#study-play")
    page.wait_for_timeout(12000)
    video = page.video
    context.close()
    path = ARTIFACTS / "independent-replay.webm"
    data = Path(video.path()).read_bytes()
    with path.open("xb") as stream:
        stream.write(data)
    page = browser.new_page()
    page.set_content("<video muted></video>")
    metadata = page.evaluate(
        """data => new Promise((resolve, reject) => {
            const video = document.querySelector('video');
            const timeout = setTimeout(() => reject(Error('WebM playback timeout')), 12000);
            video.onerror = () => reject(Error('WebM playback failed'));
            video.onended = () => {
                clearTimeout(timeout);
                resolve({
                    width: video.videoWidth, height: video.videoHeight, seconds: video.duration,
                    frames: video.getVideoPlaybackQuality().totalVideoFrames
                });
            };
            video.src = 'data:video/webm;base64,' + data;
            video.playbackRate = 4;
            video.play().catch(reject);
        })""",
        base64.b64encode(data).decode("ascii"),
    )
    assert metadata["width"] == 1280 and metadata["height"] == 720
    assert 10 <= metadata["seconds"] <= 20 and metadata["frames"] > 0
    assert b"V_VP8" in data[:8192]
    return {
        **metadata,
        "verified": True,
        "codec": "VP8",
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan = load_plan()
    before = inventory()
    with study_server(RUN, plan, 0) as server, sync_playwright() as playwright:
        thread = Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            context = browser.new_context(viewport=VIEW)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            training = check_training(page, url)
            independent = check_independent(page, url, plan)
            records = check_records(page, url)
            assert not errors, errors
            context.close()
            try:
                video = record_video(browser, url)
            except (AssertionError, Error, OSError) as failure:
                video = {"verified": False, "error": str(failure)}
            browser.close()
            try:
                urlopen(Request(url + "/api/control", method="POST"), timeout=5)
            except HTTPError as error:
                assert error.code == 405
                error.close()
            else:
                raise AssertionError("Archive allows write requests")
        finally:
            server.shutdown()
            thread.join()
    assert before == inventory()
    write_json(
        ARTIFACTS / "browser.json",
        {
            "viewport": VIEW,
            **training,
            **independent,
            "historical_record_games": records,
            "video": video,
            "archive_inventory_unchanged": True,
            "read_only_http": True,
        },
    )


if __name__ == "__main__":
    main()
