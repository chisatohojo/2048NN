"""Render saved normal-start training pairs without executing games."""

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase735_guard import ROOT
from scripts.phase735_training_view import archive_server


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
                    page = browser.new_page(viewport={"width": 1920, "height": 1100})
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{http.server_port}")
                    page.wait_for_selector("#study-lineage option", state="attached")
                    assert page.locator("#study-lineage option").count() == 6
                    paired = page.evaluate("""async()=>{
                      const out=[];
                      const path='/api/training/game?name=phase735-';
                      for(let b=0;b<3;b++){
                        const a=await (await fetch(path+'A-'+b+'&slot=0')).json();
                        const c=await (await fetch(path+'B-'+b+'&slot=0')).json();
                        out.push(a.seed===c.seed &&
                          JSON.stringify(a.frames[0])===JSON.stringify(c.frames[0]));
                      }
                      return out;
                    }""")
                    assert paired == [True, True, True]
                    for n in (1, 4, 8):
                        page.select_option("#study-count", str(n))
                        page.wait_for_function(
                            "n=>document.querySelector('#study-boards').dataset.mode===String(n)&&"
                            "document.querySelectorAll('#study-boards .card').length===n&&"
                            "document.querySelector('#study-replay').getAttribute('aria-busy')==='false'",
                            arg=n,
                        )
                        page.screenshot(path=str(ROOT / f"training-arena-{n}.png"), full_page=True)
                    assert not errors, errors
                finally:
                    browser.close()
        finally:
            http.shutdown()
            worker.join()
    write_json(
        ROOT / "training-view-audit.json",
        {
            "models": 6,
            "modes": [1, 4, 8],
            "paired_same_seed_panels": True,
            "training_scores_not_independent_performance": True,
            "new_games": 0,
            "page_errors": errors,
        },
    )


if __name__ == "__main__":
    main()
