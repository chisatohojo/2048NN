"""Check each completed lineage in Chromium using the Phase 7.5 audit."""

import os
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import Error, sync_playwright

from scripts import verify_phase75_view as audit
from scripts.phase70_support import write_json
from scripts.phase76_run import ARTIFACTS, RUN_IDS, RUNS, lineage_plan, load_plan
from scripts.phase76_view import make_lineage_server


def verify_browser(playwright, run_id, plan):
    out = ARTIFACTS / run_id
    with (
        patch.multiple(audit, RUN=RUNS / run_id, ARTIFACTS=out),
        make_lineage_server(run_id, plan, 0) as server,
    ):
        before = audit.inventory()
        thread = Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            browser = playwright.chromium.launch(
                headless=True, args=["--disable-background-networking"]
            )
            try:
                context = browser.new_context(viewport=audit.VIEW)
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url)
                assert f"系統 {run_id[-1].upper()}" in page.locator(".kicker").text_content()
                training = audit.check_training(page, url)
                independent = audit.check_independent(page, url, lineage_plan(plan, run_id))
                records = audit.check_records(page, url)
                assert not errors, errors
                context.close()
                try:
                    assert plan["video_seed_slot"] == 0
                    video = audit.record_video(browser, url)
                except (AssertionError, Error, OSError) as failure:
                    video = {"verified": False, "error": str(failure)}
            finally:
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
        assert before == audit.inventory()
    return {
        "viewport": audit.VIEW,
        **training,
        **independent,
        "historical_record_games": records,
        "video_seed_slot": plan["video_seed_slot"],
        "video_seed": str(plan["independent_seeds"][plan["video_seed_slot"]]),
        "video": video,
        "archive_inventory_unchanged": True,
        "read_only_http": True,
    }


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    plan = load_plan()
    with sync_playwright() as playwright:
        for run_id in RUN_IDS:
            print(f"Chromium check {run_id}", flush=True)
            write_json(
                ARTIFACTS / run_id / "browser.json", verify_browser(playwright, run_id, plan)
            )


if __name__ == "__main__":
    main()
