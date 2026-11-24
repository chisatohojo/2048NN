"""Resume the fixed pilot after an observer timeout and retain every committed game."""

import json
import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from learning_2048.gen2.live_archive import LiveArchive, pair
from scripts import verify_phase73 as verify
from scripts.phase73_live import RUNS, load_plan

PLAN = Path("configs/phase73-pilot.json")
ROOT = Path("artifacts/phase73")


def assess_archive(root, plan):
    archive = LiveArchive(root, plan)
    final = pair(root / "final", 0, 0)
    summaries = []
    steps = 0
    for generation, seeds in enumerate(plan["generation_seeds"]):
        report = pair(root / "results", generation, 0)["report"]
        summaries.append({key: value for key, value in report.items() if key != "assessments"})
        for slot in range(plan["population_size"] * len(seeds)):
            game = archive.game(f"g{generation:03d}-game{slot:05d}", final["generations"])
            steps += len(game["frames"]) - 1
    return archive, final, summaries, steps


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    os.environ["PYTHONIOENCODING"] = "utf-8"
    root = RUNS / "pilot"
    plan = load_plan(PLAN)
    previous = {p.name: p.read_bytes() for p in (root / "games").iterdir()}
    initial_games = len(previous) // 2
    assert initial_games < 2560
    observer_generations = set()
    compared = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, args=["--disable-background-networking"]
        )
        with (
            verify.Sample() as sample,
            verify.launch("pilot", PLAN, 28, session="observer-resume") as (_, url, _),
        ):
            context, page = verify.open_ui(browser, url)
            page.evaluate("""() => {
              window.observedActive=[];
              new MutationObserver(() => {
                const card=document.querySelector('.live-active[data-step]:not([data-step=""])');
                if (!card) return;
                const item={id:card.dataset.game,step:Number(card.dataset.step),
                  board:[...card.querySelectorAll('.tile')].map(t=>Number(t.dataset.value))};
                if (observedActive.length<240 && !observedActive.some(
                      x=>x.id===item.id && x.step===item.step)) observedActive.push(item);
              }).observe(document.querySelector('#live-boards'),
                {attributes:true,childList:true,subtree:true});
            }""")
            # Test only: measure at a different polling rate to avoid sampling the
            # same point of every 28 ms game-start cycle. The service is unchanged.
            page.evaluate("""() => {
              const s=document.querySelector('#refresh-rate');
              s.append(new Option('25 Hz (verification)','25'));
              s.value='25'; s.dispatchEvent(new Event('change'));
            }""")
            page.click("#start")
            begin = time.monotonic()
            deadline = begin + 180
            modes_pending = True
            while time.monotonic() < deadline:
                packet = verify.packet(url)
                state = packet["state"]
                if state["status"] == "ERROR":
                    raise RuntimeError(state["error"])
                if state["finished"]:
                    break
                observer_generations.add(state["generation"])
                if modes_pending and state["generation"] >= 7 and state["evaluated"] >= 10:
                    for mode in (8, 4, 1, 8):
                        compared.extend(verify.ui_view(page, mode))
                    page.locator("#live-boards .board-button").first.click()
                    assert page.locator("#live-boards .card").count() == 1
                    page.click("#live-unzoom")
                    assert page.locator("#live-boards .card").count() == 8
                    page.screenshot(path=ROOT / "live-resumed.png")
                    modes_pending = False
                page.wait_for_timeout(140)
            else:
                raise TimeoutError("Pilot did not finish")
            duration = time.monotonic() - begin
            active = page.evaluate("window.observedActive")
            status = verify.packet(url)
            view_metrics = page.evaluate("liveViewMetrics()")
            page.wait_for_function(
                "document.querySelector('#service-state').textContent.endsWith('STOPPED')"
            )
            page.screenshot(path=ROOT / "live-completed.png")
            page.click("#replay-mode")
            frame = page.frame_locator("#replay-frame")
            frame.locator(".card").first.wait_for()
            frame.locator("#generation").select_option("19")
            frame.locator(".card[data-individual^='g019']").first.wait_for()
            page.screenshot(path=ROOT / "live-replay.png")
            page.select_option("#replay-source", "prior")
            frame.locator(".card").first.wait_for()
            assert frame.locator("#generation option").count() == 10
            page.click("#live-mode")
            page.wait_for_function(
                "document.querySelector('#service-state').textContent.endsWith('STOPPED')"
            )
            context.close()
        resources = sample.report()
        browser.close()
    assert initial_games > 0 and not modes_pending and len(observer_generations) >= 3
    assert all((root / "games" / name).read_bytes() == body for name, body in previous.items())
    archive, final, generations, steps = assess_archive(root, plan)
    assert final["games"] == 2560
    for view in compared + active:
        frames = archive.game(view["id"], 20)["frames"]
        assert frames[view["step"]]["board"] == view["board"]
    assert compared
    with (ROOT / "pilot.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {
                "final_hash": final["equivalence_sha256"],
                "final_games": final["games"],
                "verified_steps": steps,
                "preserved_games_at_resume": initial_games,
                "observed_generations_after_restart": sorted(observer_generations),
                "boards_compared": len(compared),
                "active_boards_compared": len(active),
                "live_replay_switch": True,
                "observation_duration_seconds": duration,
                "view": view_metrics,
                "metrics_after_restart": status["metrics"],
                "checkpoint_count_after_restart": status["state"]["checkpoint_count"],
                "checkpoint_seconds_after_restart": status["state"]["checkpoint_seconds"],
                "resources_after_restart": resources,
                "bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
                "generations": generations,
            },
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
