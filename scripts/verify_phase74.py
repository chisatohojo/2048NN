"""Registered engine comparisons and a Chromium concurrency/recovery check."""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.sweep_archive import SweepArchive, game_folder
from scripts.phase73_train import semantic_result
from scripts.phase74_live import RUNS, load_plan
from scripts.verify_phase73 import Sample, control, get, packet, until

ROOT = Path("artifacts/phase74")
RUN = Path("runs/phase74")
BENCH = Path("configs/phase74-benchmark.json")
UI = Path("configs/phase74-ui.json")
VIEWPORT = {"width": 1920, "height": 1080}


def command(name, plan, width, speed):
    return [
        sys.executable,
        "-m",
        "scripts.phase74_live",
        "--port",
        "0",
        "--run-id",
        name,
        "--plan",
        str(plan),
        "--width",
        str(width),
        "--speed",
        str(speed),
    ]


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def archive_stats(name):
    root = RUNS / name
    final = pair(root / "final", 0, 0)
    reports = [pair(root / "results", g, 0)["report"] for g in range(final["generations"])]
    return {
        "games": final["games"],
        "steps": sum(row["steps"] for row in reports),
        "generation_seconds": [item["generation_seconds"] for item in reports],
        "final_hash": final["equivalence_sha256"],
        "bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        "generation_best": [item["best_score"] for item in reports],
    }


def compare(left, right, generations, *, final=True):
    a, b = RUNS / left, RUNS / right
    if final:
        assert (a / "final/00000-00000.data").read_bytes() == (
            b / "final/00000-00000.data"
        ).read_bytes()
    for g in range(generations):
        p, q = pair(a / "populations", g, 0), pair(b / "populations", g, 0)
        for field in ("population", "rng", "events", "transition"):
            assert p[field] == q[field], (g, field)
        for i in range(128):
            r, s = pair(game_folder(a, g), g, i), pair(game_folder(b, g), g, i)
            assert r["game"] == s["game"] and r["genome_sha256"] == s["genome_sha256"], (g, i)
        assert semantic_result(pair(a / "results", g, 0)) == semantic_result(
            pair(b / "results", g, 0)
        ), g


def benchmark(prefix):
    plan = load_plan(BENCH)
    assert len(plan["generation_seeds"]) == 10
    benchmark_results = []
    for repetition, widths in enumerate(((1, 4, 8), (8, 4, 1)), 1):
        for width in widths:
            name = f"{prefix}-{repetition}-{width}"
            assert not (RUNS / name).exists()
            call = command(name, BENCH, width, 0) + ["--autostart", "--exit-on-complete"]
            if width == 1:
                call.append("--reference")
            with (RUN / f"{name}.txt").open("x", encoding="utf-8") as out, Sample() as sample:
                process = subprocess.run(call, stdout=out, stderr=out, timeout=300)
            assert process.returncode == 0, (name, process.returncode)
            end = json.loads((RUN / f"{name}.txt").read_text(encoding="utf-8").splitlines()[-1])
            assert end["status"] == "STOPPED" and end["write_metrics"]["commits"] > 0
            stats = archive_stats(name)
            active = sum(stats["generation_seconds"])
            benchmark_results.append(
                {
                    "run": name,
                    "repeat": repetition,
                    "width": width,
                    **stats,
                    "games_per_second": stats["games"] / active,
                    "steps_per_second": stats["steps"] / active,
                    "resources": sample.report(),
                    "output": end,
                }
            )
            print(f"{name}: {stats['games']} games; {active:.2f}s active", flush=True)
    base = benchmark_results[0]["run"]
    for item in benchmark_results[1:]:
        compare(base, item["run"], 10)
    write(
        ROOT / "benchmark.json",
        {
            "runs": benchmark_results,
            "reference": base,
            "canonical_games_equal": True,
            "final_checkpoint_equal": True,
        },
    )


@contextmanager
def launch(name, session, speed):
    path = RUN / f"{name}-{session}.txt"
    url = None
    with path.open("x", encoding="utf-8") as out:
        child = subprocess.Popen(command(name, UI, 8, speed), stdout=out, stderr=out)
        try:

            def ready():
                text = path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"LIVE (http://127\.0\.0\.1:\d+)", text)
                if not match and child.poll() is not None:
                    raise RuntimeError(text)
                return match

            url = until(ready).group(1)
            yield url
        finally:
            if child.poll() is None:
                if url and packet(url)["state"]["status"] in ("RUNNING", "PAUSED"):
                    control(url, "stop")
                    until(lambda: packet(url)["state"]["status"] == "STOPPED", 15)
                child.terminate()
                child.wait(timeout=10)


def opened(browser, url, *, recording=False):
    if recording:
        context = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=RUN / "video",
            record_video_size={"width": 1280, "height": 720},
        )
    else:
        context = browser.new_context(viewport=VIEWPORT)
    page = context.new_page()
    page.goto(url)
    page.wait_for_function(
        "!document.querySelector('#start').disabled || "
        "document.querySelector('#service-state').textContent.endsWith('RUNNING')"
    )
    return context, page


def active8(page):
    page.wait_for_function("document.querySelectorAll('#live-boards .live-active').length===8")


def capture(page):
    return page.locator("#live-boards .card").evaluate_all(
        """cards=>cards.filter(c=>c.dataset.game&&c.dataset.step).map(c=>({
          id:c.dataset.game,step:Number(c.dataset.step),individual:c.dataset.individual,
          board:[...c.querySelectorAll('.tile')].map(t=>Number(t.dataset.value)),
          active:c.classList.contains('live-active')
        }))"""
    )


def fit(page):
    return page.evaluate("""() => document.documentElement.scrollWidth<=innerWidth &&
      [...document.querySelectorAll('#live-boards .card,.card .tile,.card-meta,.sweep-game')]
      .every(x=>x.scrollWidth<=x.clientWidth+1&&x.scrollHeight<=x.clientHeight+1&&
        x.getBoundingClientRect().bottom<=innerHeight)""")


def speed(page, value):
    page.select_option("#speed", str(value))
    if value:
        page.wait_for_function(
            "rate=>document.querySelector('#active-status').textContent"
            ".includes('最大 '+rate+' 手/秒')",
            arg=value,
        )
    else:
        page.wait_for_function(
            "document.querySelector('#active-status').textContent.includes('高速学習')"
        )


def video_info(browser):
    path = ROOT / "sweep-live.webm"
    page = browser.new_page()
    page.set_content("<video muted></video>")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    try:
        result = page.evaluate(
            """async data=> {
          const video=document.querySelector('video');
          return new Promise((resolve,reject)=>{
            const timer=setTimeout(()=>reject(Error('Playback timeout')),18000);
            video.onerror=()=>reject(Error('WebM decoding error'));
            video.onended=()=>{
              clearTimeout(timer);
              resolve({width:video.videoWidth,height:video.videoHeight,seconds:video.duration,
                frames:video.getVideoPlaybackQuality().totalVideoFrames});
            };
            video.src='data:video/webm;base64,'+data;video.playbackRate=4;
            video.play().catch(reject);
          });
        }""",
            data,
        )
        assert result["frames"] > 0 and 1280 == result["width"] and 720 == result["height"]
        return result
    finally:
        page.close()


def first_observation(playwright, name):
    observations = []
    with Sample() as sample, launch(name, "observe", 20) as url:
        browser = playwright.chromium.launch(
            headless=True, args=["--disable-background-networking"]
        )
        context, page = opened(browser, url)
        page.click("#start")
        active8(page)
        first = capture(page)
        assert len(first) == 8 and len({item["individual"] for item in first}) == 8
        for count in (8, 4, 1, 8):
            page.select_option("#live-count", str(count))
            assert page.locator("#live-boards .card").count() == count and fit(page)
            file = ROOT / f"sweep-{count}.png"
            if not file.exists():
                page.screenshot(path=file)
            observations += capture(page)
        page.locator("#live-boards .board-button").first.click()
        assert page.locator("#live-boards .card").count() == 1
        page.click("#live-unzoom")
        active8(page)
        for setting in (2, 5, 10, 20):
            speed(page, setting)
        first_ids = {item["id"] for item in first}
        page.wait_for_function(
            """ids=>[...document.querySelectorAll('.card.live-active')]
                               .some(el=>!ids.includes(el.dataset.game))""",
            arg=list(first_ids),
        )
        observations += capture(page)
        context.set_offline(True)
        page.wait_for_function(
            "document.querySelector('#service-state').textContent.includes('再接続中')"
        )
        context.set_offline(False)
        page.wait_for_function(
            "document.querySelector('#service-state').textContent.endsWith('RUNNING')"
        )
        assert page.evaluate("sweepViewMetrics().recoveries") > 0
        browser.close()
        before = packet(url)
        time.sleep(0.40)
        after = packet(url)
        assert after["sequence"] > before["sequence"] and after["state"]["status"] == "RUNNING"
        browser = playwright.chromium.launch(
            headless=True, args=["--disable-background-networking"]
        )
        context, page = opened(browser, url)
        active8(page)
        page.click("#pause")
        page.wait_for_function(
            "document.querySelector('#service-state').textContent.endsWith('PAUSED')"
        )
        paused = packet(url)
        delta = get(url + "/api/live?since=" + str(paused["sequence"]))
        assert delta["state"] is None and delta["boards"] == {}
        assert paused["state"]["completed_games"] == packet(url)["state"]["completed_games"]
        page.click("#resume")
        active8(page)
        page.click("#stop")
        stopped = until(lambda: (p if (p := packet(url))["state"]["status"] == "STOPPED" else None))
        browser.close()
    snapshot_g = stopped["state"]["generation"]
    path = RUNS / name / "progress" / f"{snapshot_g:05d}"
    key = layout(path.parent, path.name)[-1]
    progress = pair(path, *key)
    assert 2 <= len(progress["active"]) <= 8 and all(
        g["step_count"] > 0 for g in progress["active"]
    )
    return observations, {
        "stopped_generation": snapshot_g,
        "committed_at_stop": stopped["state"]["completed_games"],
        "saved_inflight": len(progress["active"]),
        "browser_close_sequence_advanced": True,
        "full_packet_bytes": len(json.dumps(paused).encode()),
        "unchanged_delta_bytes": len(json.dumps(delta).encode()),
        "sampling_before_restart": sample.report(),
        "packet_before_restart": stopped["metrics"],
    }


def second_observation(playwright, name, observations):
    measurements = {}
    with Sample() as sample, launch(name, "resume", 20) as url:
        browser = playwright.chromium.launch(
            headless=True, args=["--disable-background-networking"]
        )
        context, page = opened(browser, url, recording=True)
        page.click("#start")
        active8(page)
        observations.extend(capture(page))
        speed(page, 0)
        page.wait_for_function(
            """() => [...document.querySelectorAll('.card.live-active')].some(
                        p=>p.dataset.individual.startsWith('g001'))"""
        )
        speed(page, 20)
        active8(page)
        page.screenshot(path=ROOT / "sweep-transition.png")
        observations.extend(capture(page))
        page.wait_for_timeout(9500)
        speed(page, 0)
        measurements["view"] = page.evaluate("sweepViewMetrics()")
        video = page.video
        context.close()
        video.save_as(ROOT / "sweep-live.webm")
        finished = until(lambda: (p if (p := packet(url))["state"]["finished"] else None), 60)
        page = browser.new_page(viewport=VIEWPORT)
        page.goto(url)
        page.click("#replay-mode")
        frame = page.frame_locator("#replay-frame")
        frame.locator(".card").first.wait_for()
        frame.locator("#generation").select_option("1")
        frame.locator(".card[data-individual^='g001']").first.wait_for()
        page.screenshot(path=ROOT / "sweep-replay.png")
        try:
            clip = video_info(browser)
        except Exception as error:
            clip = {"error": str(error)}
        measurements.update(
            packet_after_restart=finished["metrics"],
            write_metrics_after_restart=finished["state"]["write_metrics"],
            video=clip,
            replay=True,
        )
        browser.close()
    measurements["sampling_after_restart"] = sample.report()
    return measurements


def observe(name):
    bench = json.loads((ROOT / "benchmark.json").read_bytes())
    assert bench["canonical_games_equal"]
    assert not (RUNS / name).exists()
    plan = load_plan(UI)
    assert plan["generation_seeds"] == load_plan(BENCH)["generation_seeds"][:2]
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    with sync_playwright() as playwright:
        observations, result = first_observation(playwright, name)
        root = RUNS / name
        before = {p: p.read_bytes() for p in (root / "games").rglob("*") if p.is_file()}
        result.update(second_observation(playwright, name, observations))
        assert all(p.read_bytes() == body for p, body in before.items())
    compare(bench["reference"], name, 2, final=False)
    archive = SweepArchive(root, plan)
    for view in observations:
        actual = archive.game(view["id"], 2)["frames"][view["step"]]["board"]
        assert actual == view["board"], view
    result.update(
        archive=archive_stats(name),
        boards_compared=len(observations),
        active_boards_compared=sum(s["active"] for s in observations),
        canonical_prefix_equal=True,
        no_rewritten_committed_games=True,
    )
    write(ROOT / "observation.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bench", "observe"))
    parser.add_argument("--id", required=True)
    args = parser.parse_args()
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if args.stage == "bench":
        benchmark(args.id)
    else:
        observe(args.id)


if __name__ == "__main__":
    main()
