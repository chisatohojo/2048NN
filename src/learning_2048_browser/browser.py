"""Playwright owns keyboard input; the observer owns no writable game API."""

import os
from contextlib import suppress
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

from learning_2048_browser.server import REPOSITORY
from learning_2048_browser.state import KEYS, State

SETTLED = """async () => {
  let timer;
  try { return await Promise.race([window.observe2048.settled(),
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('Animation timeout')), 5000);
    })]);
  } finally {clearTimeout(timer);}
}"""


class BrowserGame:
    def __init__(self, url, *, headless=False, fast_render=False):
        self.url, self.headless, self.fast_render = url, headless, fast_render
        self.playwright = self.browser = self.context = self.page = None
        self.owned_processes = []

    def __enter__(self):
        cache = Path.cwd() / ".tools/playwright"
        if not cache.exists():
            cache = REPOSITORY / ".tools/playwright"
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))
        try:
            self.playwright = sync_playwright().start()
            self.browser = self.playwright.chromium.launch(headless=self.headless)
            self.owned_processes = [
                (p.pid, p.create_time()) for p in psutil.Process().children(recursive=True)
            ]
            self.context = self.browser.new_context(viewport={"width": 1160, "height": 1000})
            self.context.route(
                "**/*",
                lambda route: route.continue_()
                if route.request.url.startswith(self.url + "/")
                else route.abort(),
            )
            self.page = self.context.new_page()
            self.page.set_default_timeout(5000)
            self.page.goto(self.url, wait_until="load")
            self.frame = self.page.frame(name="game")
            self.frame.wait_for_function(
                "() => {try {return !!observe2048.read();} catch {return false;}}"
            )
            if self.fast_render:
                self.frame.add_style_tag(
                    content=".tile,.tile-inner,.score-addition {"
                    "transition-duration:0s!important;animation-duration:0s!important;"
                    "animation-delay:0s!important;}"
                )
            self.owned_processes = [
                (p.pid, p.create_time()) for p in psutil.Process().children(recursive=True)
            ]
            return self
        except BaseException:
            self.close()
            raise

    def read(self, *, settled=True):
        return State.parse(self.frame.evaluate(SETTLED if settled else "() => observe2048.read()"))

    def press(self, action):
        self.page.locator("#game").focus()
        self.frame.locator("body").press(KEYS[action])
        return self.read()

    def restart(self):
        self.frame.locator(".restart-button").click()
        return self.read()

    def continue_manually(self):
        self.frame.locator(".keep-playing-button").click()
        return self.read()

    def close(self):
        with suppress(psutil.Error):
            self.owned_processes = list(
                set(
                    self.owned_processes
                    + [(p.pid, p.create_time()) for p in psutil.Process().children(recursive=True)]
                )
            )
        for obj in (self.context, self.browser, self.playwright):
            if obj is not None:
                with suppress(Exception):
                    obj.stop() if obj is self.playwright else obj.close()
        # Only descendants launched by this instance, with PID-reuse protection.
        survivors = []
        for pid, created in self.owned_processes:
            with suppress(psutil.Error):
                process = psutil.Process(pid)
                if process.create_time() == created:
                    process.terminate()
                    survivors.append(process)
        _, alive = psutil.wait_procs(survivors, timeout=3)
        for process in alive:
            with suppress(psutil.Error):
                process.kill()

    def __exit__(self, *_):
        self.close()
