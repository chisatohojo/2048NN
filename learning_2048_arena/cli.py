"""Open one Chromium window for the local spectator; Ctrl+C or Stop closes it."""

import argparse
import os
from pathlib import Path

import psutil

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from playwright.sync_api import Error, sync_playwright

from learning_2048_arena.arena import Arena, Models
from learning_2048_arena.server import ArenaServer
from learning_2048_browser.server import REPOSITORY


def run(
    *,
    count=99,
    mode="challenge",
    family="B",
    root=Path("runs/phase5"),
    headless=False,
    port=18745,
):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(REPOSITORY / ".tools" / "playwright"))
    process = psutil.Process()

    def descendants():
        found = set()
        for child in process.children(recursive=True):
            try:
                found.add((child.pid, child.create_time()))
            except psutil.Error:
                pass
        return found

    before = descendants()
    owned = set()
    models = Models(enable_phase61=True)
    arena = Arena(models, root, count=count, mode=mode, family=family)
    try:
        with ArenaServer(arena, port=port) as server, sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                str(root / "browser-profile"),
                headless=headless,
                viewport={"width": 1920, "height": 1080},
            )
            try:
                owned.update(descendants())
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(server.url, wait_until="domcontentloaded")
                owned.update(descendants())
                print(f"観戦画面: {server.url}", flush=True)
                while not server.stop_event.is_set() and not page.is_closed():
                    try:
                        owned.update(descendants())
                        page.wait_for_timeout(100)
                    except Error:
                        if not page.is_closed():
                            raise
            finally:
                context.close()
    finally:
        owned.update(descendants())
        remaining = []
        for pid, created in owned - before:
            try:
                child = psutil.Process(pid)
                if child.create_time() == created:
                    child.terminate()
                    remaining.append(child)
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(remaining, timeout=3)
        for child in alive:
            try:
                child.kill()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(alive, timeout=3)
        if alive:
            raise RuntimeError("観戦プロセスの終了を確認できません")
        models.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=99)
    parser.add_argument("--mode", choices=("challenge", "versus", "paired"), default="challenge")
    parser.add_argument("--family", choices=("A", "B", "C"), default="B")
    parser.add_argument("--root", type=Path, default=Path("runs/phase5"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--port", type=int, default=18745)
    try:
        run(**vars(parser.parse_args()))
    except KeyboardInterrupt:
        print("観戦を終了しました。", flush=True)


if __name__ == "__main__":
    main()
