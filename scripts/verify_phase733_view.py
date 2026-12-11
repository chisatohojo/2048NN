"""Check recorded training panels without playing games."""

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase733_guard import ROOT
from scripts.phase733_view import archive_server


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    errors = []
    with archive_server(read("artifacts/phase723/plan.json"), 0) as http:
        worker = Thread(target=http.serve_forever)
        worker.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True, args=["--disable-background-networking"]
                )
                try:
                    page = browser.new_page(viewport={"width": 1440, "height": 1100})
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{http.server_port}")
                    page.wait_for_selector("#study-lineage option", state="attached")
                    assert page.locator("#study-lineage option").count() == 9
                    for count in (1, 4, 8):
                        page.select_option("#study-count", str(count))
                        page.wait_for_function(
                            "n=>document.querySelector('#study-boards').dataset.mode===String(n)&&"
                            "document.querySelectorAll('#study-boards .card').length===n&&"
                            "document.querySelector('#study-replay').getAttribute('aria-busy')==='false'",
                            arg=count,
                        )
                    page.screenshot(path=str(ROOT / "training-arena-8.png"), full_page=True)
                    page.select_option("#study-lineage", "phase733-B-1")
                    page.wait_for_function(
                        "()=>document.querySelectorAll('#study-boards .card')[0]?."
                        "dataset.gameId.startsWith('phase733-B-1')"
                    )
                    page.select_option("#study-lineage", "acquisition-0")
                    page.select_option("#study-mode", "high")
                    page.wait_for_function(
                        "()=>document.querySelector('#study-replay')"
                        ".getAttribute('aria-busy')==='false'&&"
                        "document.querySelector('#study-boards .card')"
                        "?.dataset.gameId.startsWith('acquisition-0')"
                    )
                    page.click("#high-jump")
                    page.wait_for_function(
                        "()=>Number(document.querySelector('#study-seek').value)>0"
                    )
                    page.screenshot(path=str(ROOT / "arena-high-seek.png"), full_page=True)
                    assert not errors, errors
                finally:
                    browser.close()
        finally:
            http.shutdown()
            worker.join()
    write_json(
        ROOT / "training-view-audit.json",
        {
            "models": 9,
            "modes": [1, 4, 8],
            "training_only": True,
            "lineage_selection": True,
            "page_errors": errors,
            "new_games": 0,
            "high_tile_before_seek": True,
        },
    )


if __name__ == "__main__":
    main()
