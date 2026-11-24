"""Exercise independent service processes and compare live/observed training archives."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import psutil
from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import LiveArchive, pair
from scripts.phase73_live import RUNS, load_plan
from scripts.phase73_train import semantic_result

ROOT = Path("artifacts/phase73")
RUN = Path("runs/phase73")
VIEW = {"width": 1920, "height": 1080}


def until(condition, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        result = condition()
        if result:
            return result
        time.sleep(0.05)
    raise TimeoutError("Service condition did not arrive")


def get(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def packet(url):
    return get(url + "/api/live")


def control(url, action):
    request = Request(
        url + "/api/control",
        data=json.dumps({"action": action}).encode(),
        headers={
            "Content-Type": "application/json",
            "Origin": url,
            "X-Evolution-Token": packet(url)["control_token"],
        },
    )
    with urlopen(request, timeout=5) as response:
        assert response.status == 202


def command(name, plan, gap, auto):
    base = [
        sys.executable,
        "-m",
        "scripts.phase73_live",
        "--port",
        "0",
        "--run-id",
        name,
        "--plan",
        str(plan),
        "--gap-ms",
        str(gap),
    ]
    return [*base, "--autostart", "--exit-on-complete"] if auto else base


@contextmanager
def launch(name, plan, gap, *, auto=False, session="first"):
    path = RUN / f"{name}-{session}.txt"
    with path.open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command(name, plan, gap, auto), stdout=log, stderr=log)
        try:

            def ready():
                log_text = path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"LIVE (http://127\.0\.0\.1:\d+)", log_text)
                if not match and child.poll() is not None:
                    raise RuntimeError(log_text)
                return match

            url = until(ready).group(1)
            yield child, url, path
        finally:
            if child.poll() is None:
                try:
                    state = packet(url)["state"]
                    if state["status"] in ("RUNNING", "PAUSED"):
                        control(url, "stop")
                        until(lambda: packet(url)["state"]["status"] == "STOPPED", 8)
                except (TimeoutError, OSError, UnboundLocalError):
                    pass
                child.terminate()
                child.wait(timeout=10)


class Sample:
    def __init__(self):
        self.root = psutil.Process()
        self.stop = Event()
        self.units = {}
        self.initial = {self.root.pid, *(p.pid for p in self.root.children(recursive=True))}
        self.peaks = {"python": 0, "browser": 0, "tree": 0}
        self.started = time.monotonic()
        self.worker = Thread(target=self.measure, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()

    def measure(self):
        while not self.stop.is_set():
            sums = {"python": 0, "browser": 0, "tree": 0}
            for process in [self.root, *self.root.children(recursive=True)]:
                try:
                    name = process.name().lower()
                    rss = process.memory_info().rss
                    cpu = process.cpu_times()
                    total = cpu.user + cpu.system
                    identifier = (process.pid, process.create_time())
                except psutil.NoSuchProcess:
                    continue
                sums["tree"] += rss
                for key, proc_names in (
                    ("python", ("python",)),
                    ("browser", ("chrome", "chromium", "headless")),
                ):
                    if any(x in name for x in proc_names):
                        sums[key] += rss
                start, _ = self.units.get(
                    identifier, (total if process.pid in self.initial else 0, 0)
                )
                self.units[identifier] = (start, total)
            for key in sums:
                self.peaks[key] = max(sums[key], self.peaks[key])
            self.stop.wait(0.10)

    def report(self):
        seconds = time.monotonic() - self.started
        cpu = sum(end - start for start, end in self.units.values())
        return {
            "wall_seconds": seconds,
            "tree_cpu_percent_one_core": 100 * cpu / seconds,
            "peak_rss_bytes": self.peaks,
        }


def open_ui(browser, url):
    context = browser.new_context(viewport=VIEW)
    page = context.new_page()
    page.goto(url)
    page.wait_for_function(
        "document.querySelector('#service-state').textContent.includes('STOPPED')"
        " || document.querySelector('#service-state').textContent.includes('RUNNING')"
    )
    page.select_option("#refresh-rate", "10")
    return context, page


def capture_boards(page):
    return page.locator("#live-boards .card").evaluate_all(
        """cards => cards.filter(c=>c.dataset.game&&c.dataset.step).map(c=>({
          id:c.dataset.game, step:Number(c.dataset.step),
          board:[...c.querySelectorAll('.tile')].map(t=>Number(t.dataset.value)),
          active:c.classList.contains('live-active')
        }))"""
    )


def ui_view(page, count, path=None):
    page.select_option("#live-count", str(count))
    page.wait_for_function(
        "n=>document.querySelectorAll('#live-boards .card').length===n", arg=count
    )
    assert page.evaluate("""() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll(
        '#live-boards .card,.card .tile,.card .card-head,.card .card-meta')]
        .every(x=>x.scrollWidth<=x.clientWidth+1 && x.scrollHeight<=x.clientHeight+1 &&
        x.getBoundingClientRect().bottom<=innerHeight)""")
    if path is not None:
        page.screenshot(path=path)
    return capture_boards(page)


def hard_controls(browser, url, page, context, name, plan, gap):
    assert page.locator("#start").is_disabled()
    try:
        control(url, "start")
    except HTTPError as error:
        assert error.code == 409
        error.close()
    else:
        raise AssertionError("Second start accepted")
    second = subprocess.run(command(name, plan, gap, False), capture_output=True, timeout=10)
    assert second.returncode != 0
    assert b"locking" in second.stderr or b"PermissionError" in second.stderr
    page.click("#pause")
    page.wait_for_function(
        "document.querySelector('#service-state').textContent.endsWith('PAUSED')"
    )
    frozen = packet(url)["state"]["completed_games"]
    page.wait_for_timeout(250)
    assert packet(url)["state"]["completed_games"] == frozen
    page.click("#resume")
    until(lambda: packet(url)["state"]["completed_games"] > frozen)
    page.select_option("#live-count", "4")
    page.wait_for_function("document.querySelectorAll('#live-boards .card').length === 4")
    context.set_offline(True)
    page.wait_for_function(
        "document.querySelector('#service-state').textContent.includes('再接続中')"
    )
    before = packet(url)["state"]["completed_games"]
    page.wait_for_timeout(350)
    context.set_offline(False)
    page.wait_for_function(
        "document.querySelector('#service-state').textContent.endsWith('RUNNING')"
    )
    assert page.evaluate("liveViewMetrics().recoveries") > 0
    assert packet(url)["state"]["completed_games"] > before
    context.close()
    closed = packet(url)["state"]["completed_games"]
    until(lambda: packet(url)["state"]["completed_games"] >= closed + 4)
    context, page = open_ui(browser, url)
    page.wait_for_function("document.querySelectorAll('#live-boards .card').length===8")
    page.click("#stop")
    until(lambda: packet(url)["state"]["status"] == "STOPPED")
    done = packet(url)["state"]["completed_games"]
    assert done < 384
    frames = page.evaluate("liveViewMetrics()")
    context.close()
    return {
        "paused_at": frozen,
        "closed_at": closed,
        "stopped_at": done,
        "reconnected_metrics": frames,
        "duplicate_start_rejected": True,
    }


def run_case(name, plan, gap, behavior, browser=None):
    observations = []
    more = {}
    with Sample() as sample, launch(name, plan, gap, auto=behavior == "A") as (proc, url, log):
        if behavior == "A":
            assert proc.wait(timeout=180) == 0
            more["events"] = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        else:
            context, page = open_ui(browser, url)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.click("#start")
            page.wait_for_function(
                "document.querySelector('#checkpoint-status').textContent.includes('ゲーム')"
            )
            if behavior == "C":
                page.wait_for_function("document.querySelectorAll('#live-boards .card').length===8")
                more.update(hard_controls(browser, url, page, context, name, plan, gap))
                more["before_restart_metrics"] = packet(url)["metrics"]
            else:
                seen = set()
                end = time.monotonic() + 180
                while time.monotonic() < end:
                    status = packet(url)
                    assert status["state"]["status"] != "ERROR", status["state"]["error"]
                    if status["state"]["finished"]:
                        break
                    seen.add(status["state"]["generation"])
                    generation = status["state"]["generation"]
                    if behavior == "pilot" and generation == 2 and "views" not in more:
                        more["views"] = True
                        for count in (8, 4, 1, 8):
                            output = ROOT / f"live-{count}.png"
                            observations.extend(
                                ui_view(page, count, output if not output.exists() else None)
                            )
                        page.locator("#live-boards .board-button").first.click()
                        assert page.locator("#live-boards .card").count() == 1
                        page.click("#live-unzoom")
                        assert page.locator("#live-boards .card").count() == 8
                    if behavior == "pilot" and generation >= 3 and "active_confirmed" not in more:
                        page.wait_for_function(
                            "document.querySelector('#live-boards .live-active"
                            '[data-step]:not([data-step=""])\')',
                            timeout=15000,
                        )
                        active = capture_boards(page)
                        if any(x["active"] for x in active):
                            observations.extend(active)
                            page.screenshot(path=ROOT / "live-active.png")
                            more["active_confirmed"] = True
                    page.wait_for_timeout(150)
                else:
                    raise TimeoutError("Trial completion timeout")
                assert len(seen) >= 3 and not errors, errors
                more["observed_generations"] = sorted(seen)
                more["events"] = status["metrics"]
                more["view"] = page.evaluate("liveViewMetrics()")
                if behavior == "pilot":
                    assert more.get("active_confirmed") and more.get("views")
                    page.screenshot(path=ROOT / "live-completed.png")
                    page.click("#replay-mode")
                    frame = page.frame_locator("#replay-frame")
                    frame.locator(".card").first.wait_for()
                    frame.locator("#generation").select_option("19")
                    frame.locator(".card[data-individual^='g019']").first.wait_for()
                    page.select_option("#replay-source", "prior")
                    frame.locator(".card").first.wait_for()
                    assert frame.locator("#generation option").count() == 10
                    page.click("#live-mode")
                    page.wait_for_function(
                        "document.querySelector('#service-state').textContent.endsWith('STOPPED')"
                    )
                    more["live_replay_switch"] = True
                context.close()
    more["resources"] = sample.report()
    if behavior == "C":
        root = RUNS / name
        committed = {p.name: p.read_bytes() for p in (root / "games").glob("*")}
        with Sample() as resumed_sample, launch(name, plan, gap, session="resume") as (_, url, _):
            context, page = open_ui(browser, url)
            page.click("#start")

            def completed():
                response = packet(url)
                if response["state"]["status"] == "ERROR":
                    raise RuntimeError(response["state"]["error"])
                return response if response["state"]["finished"] else None

            done = until(completed, 180)
            more["after_restart_metrics"] = done["metrics"]
            context.close()
        more["restart_resources"] = resumed_sample.report()
        assert all((root / "games" / file).read_bytes() == body for file, body in committed.items())
    root = RUNS / name
    config = load_plan(plan)
    archive = LiveArchive(root, config)
    final = pair(root / "final", 0, 0)
    compared = 0
    for view in observations:
        decoded = archive.game(view["id"], final["generations"])
        assert decoded["frames"][view["step"]]["board"] == view["board"]
        compared += 1
    more.update(
        final_hash=final["equivalence_sha256"],
        final_games=final["games"],
        boards_compared=compared,
        active_boards_compared=sum(v["active"] for v in observations),
        bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        generations=[
            {k: v for k, v in pair(root / "results", g, 0)["report"].items() if k != "assessments"}
            for g in range(final["generations"])
        ],
    )
    return more


def compare_cases(plan, names):
    reference = RUNS / names[0]
    for name in names[1:]:
        current = RUNS / name
        assert (reference / "final/00000-00000.data").read_bytes() == (
            current / "final/00000-00000.data"
        ).read_bytes()
        for g, seeds in enumerate(plan["generation_seeds"]):
            old = pair(reference / "populations", g, 0)
            new = pair(current / "populations", g, 0)
            for field in ("population", "rng", "events", "transition"):
                assert old[field] == new[field]
            for slot in range(32 * len(seeds)):
                old = pair(reference / "games", g, slot)
                new = pair(current / "games", g, slot)
                assert (old["game"], old["genome_sha256"]) == (new["game"], new["genome_sha256"])
            assert semantic_result(pair(reference / "results", g, 0)) == semantic_result(
                pair(current / "results", g, 0)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "pilot"))
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    os.environ["PYTHONIOENCODING"] = "utf-8"
    plan = Path(f"configs/phase73-{args.stage}.json")
    config = load_plan(plan)
    names = [f"{args.prefix}-{key.lower()}" for key in ("A", "B", "C")]
    results = {}
    if args.stage == "gate":
        results["A"] = run_case(names[0], plan, 50, "A")
    else:
        assert json.loads((ROOT / "gate.json").read_bytes())["equivalent"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, args=["--disable-background-networking"]
        )
        if args.stage == "gate":
            for key, name in zip(("B", "C"), names[1:], strict=True):
                results[key] = run_case(name, plan, 50, key, browser)
            compare_cases(config, names)
            results["equivalent"] = True
        else:
            results = run_case(args.prefix, plan, 28, "pilot", browser)
        browser.close()
    with (ROOT / f"{args.stage}.json").open("x", encoding="utf-8", newline="\n") as output:
        json.dump(results, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
