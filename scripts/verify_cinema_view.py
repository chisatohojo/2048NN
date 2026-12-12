"""Verify the full-HD film canvas and source-driven ending without new games."""
# ruff: noqa: E501

import hashlib
import json
import os
from pathlib import Path
from threading import Thread

import psutil
from playwright.sync_api import sync_playwright

from learning_2048.cinema.server import server

ROOT = Path("artifacts/cinema")


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    errors = []
    with server("runs/cinema/movie.json", 0) as http:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-background-networking",
                        "--renderer-process-limit=1",
                        "--disable-extensions",
                        "--disable-site-isolation-trials",
                        "--js-flags=--max-old-space-size=256",
                    ],
                )
                try:
                    page = browser.new_page(viewport={"width": 1920, "height": 1080})
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{http.server_port}")
                    page.wait_for_selector("#play:not([disabled])")
                    print(
                        "MEM ready",
                        [
                            (p.name(), p.memory_info().rss)
                            for p in [psutil.Process(), *psutil.Process().children(recursive=True)]
                        ],
                        flush=True,
                    )
                    probes = page.evaluate("""()=>{
                      const m=CINEMA.movie;
                      const times={untrained:m.scenes.find(s=>s.kind==='untrained').start+1,
                        learning:m.scenes.filter(s=>s.kind==='training').at(-1).start+6,
                        goal:m.scenes.find(s=>s.kind==='goal').start+1,
                        ending:m.duration-1};
                      return {times,duration:m.duration,mime:['video/mp4;codecs=avc1.42E01E,mp4a.40.2','video/mp4','video/webm;codecs=vp8,opus'].filter(x=>MediaRecorder.isTypeSupported(x))};
                    }""")
                    for label, time in probes["times"].items():
                        state = page.evaluate(
                            "t=>{CINEMA.renderAt(t);return CINEMA.current;}", time
                        )
                        if label == "untrained":
                            assert state["updates"] == 0 and state["completed"] == 0
                        if label in ("goal", "ending"):
                            assert state["goal_reached"] and max(state["board"]) == 4096
                        page.locator("#controls").evaluate("e=>e.style.display='none'")
                        page.screenshot(path=str(ROOT / f"cinema-{label}-1920x1080.png"))
                        print(
                            "MEM",
                            label,
                            [
                                (p.name(), p.memory_info().rss)
                                for p in [
                                    psutil.Process(),
                                    *psutil.Process().children(recursive=True),
                                ]
                            ],
                            flush=True,
                        )
                    page.locator("#language").evaluate(
                        "e=>{e.value='en';e.dispatchEvent(new Event('change'));}"
                    )
                    page.evaluate(
                        "CINEMA.renderAt(CINEMA.movie.scenes.find(s=>s.kind==='frozen').start+2)"
                    )
                    page.screenshot(path=str(ROOT / "cinema-english-1920x1080.png"))
                    assert page.evaluate(
                        "document.documentElement.scrollWidth===1920 && document.documentElement.scrollHeight===1080"
                    )
                    assert not errors, errors
                finally:
                    browser.close()
        finally:
            http.shutdown()
            thread.join()
    with (ROOT / "view-audit.json").open("x", encoding="utf8") as f:
        json.dump(
            {
                "resolution": [1920, 1080],
                "source_goal_verified": True,
                "untrained_zero_updates": True,
                "languages": ["ja", "en"],
                "new_games": 0,
                "errors": errors,
                "renderer_sha256": hashlib.sha256(
                    Path("src/learning_2048/cinema/static/cinema.js").read_bytes()
                ).hexdigest(),
                **probes,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
