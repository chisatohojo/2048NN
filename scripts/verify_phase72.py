"""Audit saved trajectories and exercise the local replay arena in bundled Chromium."""

import base64
import json
import os
import time
from functools import partial
from pathlib import Path
from threading import Thread

import psutil
from playwright.sync_api import sync_playwright

from learning_2048.gen2.replay import ReplayArchive
from learning_2048.gen2.replay_server import server

ROOT = Path("artifacts/phase72")
RUN = Path("runs/phase72")
VIEWPORT = {"width": 1920, "height": 1080}


def clock_and_rss():
    process = psutil.Process()
    cpu = 0
    rss = 0
    for child in [process, *process.children(recursive=True)]:
        try:
            times = child.cpu_times()
            cpu += times.user + times.system
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return cpu, rss


def wait_cards(page, count, generation=None):
    page.wait_for_function(
        """([n,g]) => document.querySelectorAll('.card').length === n &&
        (g === null || [...document.querySelectorAll('.card')].every(
          card => card.dataset.individual.startsWith(g)))""",
        arg=[count, generation],
    )


def compare_visible(page, archive):
    results = page.locator(".card").evaluate_all(
        """cards => cards.map(c => ({
          id:c.dataset.game, step:Number(c.dataset.step),
          board:[...c.querySelectorAll('.tile')].map(t=>Number(t.dataset.value)),
          score:c.querySelector('.card-meta').textContent
        }))"""
    )
    for visible in results:
        frame = archive.replay(visible["id"])["frames"][visible["step"]]
        assert frame["board"] == visible["board"]
        assert visible["score"].startswith(f"得点 {frame['score']:,}　")
    return len(results)


def verify_layout(page):
    fit = page.evaluate("""() => ({
      overflow:document.documentElement.scrollWidth > innerWidth,
      clipped:[...document.querySelectorAll('.tile,.card-head,.card-meta')].filter(
        el => el.scrollWidth > el.clientWidth+1 || el.scrollHeight > el.clientHeight+1
      ).length,
      minTile:Math.min(...[...document.querySelectorAll('.tile')].map(
        x=>x.getBoundingClientRect().width)),
      tileFont:getComputedStyle(document.querySelector('.tile')).fontSize,
      finalCardBottom:Math.max(...[...document.querySelectorAll('.card')].map(
        x=>x.getBoundingClientRect().bottom))
    })""")
    assert not fit["overflow"] and not fit["clipped"] and fit["finalCardBottom"] <= 1080, fit
    return fit


def check_modes(page, archive):
    metrics = []
    checked = 0
    for count in (1, 4, 8):
        page.evaluate("window.scrollTo(0,0)")
        started = time.perf_counter()
        page.select_option("#count", str(count))
        wait_cards(page, count)
        load_ms = (time.perf_counter() - started) * 1000
        page.locator("#seek").evaluate(
            "(el) => {el.value=42;el.dispatchEvent(new Event('input'));}"
        )
        checked += compare_visible(page, archive)
        fit = verify_layout(page)
        page.screenshot(path=ROOT / f"arena-{count}.png")
        seeks = page.locator("#seek").evaluate(
            """el => Array.from({length:60},(_,i) => {
              const t=performance.now();el.value=(i*7)%(Number(el.max)+1);
              el.dispatchEvent(new Event('input'));document.querySelector('.board').offsetWidth;
              return performance.now()-t;
            }).sort((a,b)=>a-b)"""
        )
        page.click("#first")
        page.select_option("#speed", "5")
        page.click("#play")
        start_cpu, _ = clock_and_rss()
        started = time.perf_counter()
        rss = max(clock_and_rss()[1] for _ in tick(page, 15))
        cpu, _ = clock_and_rss()
        elapsed = time.perf_counter() - started
        assert page.locator("#play").inner_text() == "一時停止"
        page.click("#play")
        metrics.append(
            {
                "boards": count,
                "selection_to_dom_ms": load_ms,
                "seek_p50_ms": seeks[30],
                "seek_p95_ms": seeks[57],
                "process_tree_sample_peak_rss_bytes": rss,
                "process_tree_cpu_percent_of_one_core": (cpu - start_cpu) / elapsed * 100,
                **fit,
            }
        )
    return metrics, checked


def tick(page, count):
    for i in range(count):
        page.wait_for_timeout(100)
        yield i


def check_controls(page, archive):
    checked = 0
    page.click("#first")
    page.click("#forward")
    page.click("#forward")
    page.click("#back")
    assert page.locator("#seek").input_value() == "1"
    page.locator(".board-button").first.click()
    wait_cards(page, 1)
    page.click("#unzoom")
    wait_cards(page, 8)
    assert page.locator("#seek").input_value() == "1"
    page.select_option("#speed", "10")
    page.click("#restart")
    page.wait_for_function("Number(document.querySelector('#seek').value)>3")
    page.click("#play")
    frozen = page.locator("#seek").input_value()
    page.wait_for_timeout(180)
    assert page.locator("#seek").input_value() == frozen
    page.locator("#seek").evaluate(
        "(el) => {el.value=Number(el.max)-1;el.dispatchEvent(new Event('input'));}"
    )
    page.click("#play")
    page.wait_for_function("document.querySelector('#screen-status').textContent.endsWith('終了')")
    assert page.locator(".card.finished").count() == 8
    checked += compare_visible(page, archive)
    page.click("#first")
    first_end = page.locator(".card").evaluate_all(
        r"""cards=>Math.min(...cards.map(c=>Number(c.querySelector('.card-meta')
          .textContent.match(/\/ (\d+) 手/)[1])))"""
    )
    page.locator("#seek").evaluate(
        "(el,step) => {el.value=step;el.dispatchEvent(new Event('input'));}", first_end + 1
    )
    assert 0 < page.locator(".card.finished").count() < 8
    checked += compare_visible(page, archive)
    page.locator("#charts button").nth(9).click()
    wait_cards(page, 8, "g009")
    assert "g008" in page.locator("#individual-info").inner_text()
    page.screenshot(path=ROOT / "arena-generations.png")
    page.locator("#distribution").scroll_into_view_if_needed()
    assert page.locator(".dot").count() == 128
    page.screenshot(path=ROOT / "arena-statistics.png")
    page.select_option("#seed", "2")
    wait_cards(page, 8, "g009")
    page.select_option("#ranking", "seed")
    wait_cards(page, 8, "g009")
    scores = [
        archive.games[game]["score"]
        for game in page.locator(".card").evaluate_all("cards=>cards.map(c=>c.dataset.game)")
    ]
    assert scores == sorted(scores, reverse=True)
    for ranking in ("mean_score", "id", "fitness"):
        page.select_option("#ranking", ranking)
        wait_cards(page, 8, "g009")
        gen = archive.generations[9]
        sorted_people = sorted(
            gen["individuals"],
            key=lambda p: (-(p["stats"][ranking] if ranking != "id" else 0), p["id"]),
        )
        assert page.locator(".card").evaluate_all("cards=>cards.map(c=>c.dataset.individual)") == [
            p["id"] for p in sorted_people[:8]
        ]
    page.select_option("#ranking", "record")
    wait_cards(page, 1, "g009")
    assert (
        page.locator(".card").get_attribute("data-game") == gen["report"]["representative_game_id"]
    )
    page.select_option("#individual", "g009-i031")
    wait_cards(page, 1, "g009")
    page.locator("#game-list button").nth(3).click()
    wait_cards(page, 1, "g009")
    assert page.locator("#seed").input_value() == "3"
    page.select_option("#compare", "0")
    wait_cards(page, 2)
    assert "統計的な性能比較には使えません" in page.locator("#seed-note").inner_text()
    checked += compare_visible(page, archive)
    page.evaluate("window.scrollTo(0,0)")
    page.screenshot(path=ROOT / "arena-comparison.png")
    return checked


def video(browser, url):
    context = browser.new_context(
        viewport=VIEWPORT,
        record_video_dir=RUN / "video",
        record_video_size={"width": 1280, "height": 720},
    )
    page = context.new_page()
    page.goto(url)
    wait_cards(page, 8)
    page.select_option("#count", "1")
    wait_cards(page, 1)
    page.click("#play")
    page.wait_for_timeout(11000)
    handle = page.video
    context.close()
    destination = ROOT / "arena-replay.webm"
    handle.save_as(destination)
    check = browser.new_page()
    check.set_content("<video muted></video>")
    data = base64.b64encode(destination.read_bytes()).decode("ascii")
    result = check.evaluate(
        """async data => {
      const v=document.querySelector('video');
      return new Promise((resolve,reject)=>{
        const timeout=setTimeout(()=>reject(Error('WebM playback timed out')),14000);
        v.onerror=()=>reject(Error('WebM playback failed'));
        v.onended=()=>{
          clearTimeout(timeout);
          resolve({width:v.videoWidth,height:v.videoHeight,
            duration_seconds:v.duration,
            played_video_frames:v.getVideoPlaybackQuality().totalVideoFrames,
            codec_support:v.canPlayType('video/webm; codecs="vp8"')});
        };
        v.src='data:video/webm;base64,'+data;
        v.playbackRate=4;
        v.play().catch(reject);
      });
    }""",
        data,
    )
    assert 10 <= result["duration_seconds"] <= 20
    assert result["width"] == 1280 and result["height"] == 720
    assert result["played_video_frames"] > 100
    result["path"] = destination.as_posix()
    check.close()
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if any(ROOT.glob("arena-*")) or (ROOT / "browser-audit.json").exists():
        raise FileExistsError("Preserve existing arena screenshots and video before running again")
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    start = time.perf_counter()
    archive = ReplayArchive(Path("runs/phase71/pilot"))
    load = time.perf_counter() - start
    start = time.perf_counter()
    audit = archive.audit()
    audit["full_reconstruction_seconds"] = time.perf_counter() - start
    audit["archive_load_seconds"] = load
    assert audit["games"] == 1280 and audit["steps"] == 147858
    with server(archive, 0) as http, sync_playwright() as playwright:
        worker = Thread(target=partial(http.serve_forever, poll_interval=0.1), daemon=True)
        worker.start()
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            page = browser.new_page(viewport=VIEWPORT)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            url = f"http://127.0.0.1:{http.server_port}"
            page.goto(url)
            wait_cards(page, 8)
            audit["modes"], checked = check_modes(page, archive)
            audit["browser_boards_compared"] = checked + check_controls(page, archive)
            audit["chromium"] = browser.version
            assert not errors, errors
            page.close()
            try:
                audit["video"] = video(browser, url)
            except Exception as error:
                audit["video"] = {"error": str(error)}
            browser.close()
        finally:
            http.shutdown()
            worker.join()
    with (ROOT / "browser-audit.json").open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
