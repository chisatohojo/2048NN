"""Open the spectator in Chromium; Ctrl+C or the Stop button closes all owned resources."""

import argparse
import hashlib
import json
import socket
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import psutil
from playwright.sync_api import Error as PlaywrightError

from learning_2048_browser.browser import BrowserGame
from learning_2048_browser.controller import Controller
from learning_2048_browser.server import SpectatorServer
from learning_2048_browser.state import Inference

DEFAULT_MODEL = Path("runs/phase14/seed-1300000000/game-050000.npz")


def run(
    *,
    model=DEFAULT_MODEL,
    output=None,
    headless=False,
    fast_render=False,
    games=0,
    interval_ms=300,
    max_seconds=0,
    max_moves=2000,
    policy_seed=2_000_000_000,
):
    if type(games) is not int or not 0 <= games <= 10:
        raise ValueError("Use interactive mode or 1..10 operational games")
    if (
        type(interval_ms) is not int
        or not 0 <= interval_ms <= 2000
        or not 1 <= max_moves <= 2000
        or max_seconds < 0
    ):
        raise ValueError("Invalid playback/resource limits")
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path("runs/phase2/sessions") / f"{stamp}-{uuid.uuid4().hex[:6]}"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    checksum = hashlib.sha256(model.read_bytes()).hexdigest()
    inference = Inference(model, policy_seed=policy_seed)
    weights_before = hashlib.sha256(inference.model.weights.tobytes()).hexdigest()
    started = monotonic()
    summary = {
        "model": model.as_posix(),
        "model_sha256": checksum,
        "selection": "Default: best validation mean among five Phase 1.4 fixed-50k models; "
        "no browser-result reselection; explicit --model is user-selected",
        "headless": headless,
        "fast_render": fast_render,
        "policy_seed": policy_seed,
        "game_rng": "unmodified Chromium Math.random; no research evaluation seeds",
        "playwright": version("playwright"),
        "operational_demo_only": True,
        "reserved_final_used": False,
        "results": [],
    }
    game = controller = server = None
    reason, failure = "stopped", None
    with (output / "events.jsonl").open("x", encoding="utf-8") as log:
        try:
            with SpectatorServer() as server:
                summary["upstream_commit"] = server.manifest["commit"]
                summary["server_url"] = server.url
                print(f"Spectator: {server.url}  model={model}", flush=True)
                with BrowserGame(server.url, headless=headless, fast_render=fast_render) as game:
                    summary["chromium"] = game.browser.version
                    controller = Controller(
                        game, inference, server, interval_ms=interval_ms, log=log
                    )
                    if games:
                        server.enqueue({"action": "play"})
                    while True:
                        if game.page.is_closed() or not game.browser.is_connected():
                            reason = "browser_closed"
                            break
                        controller.tick()
                        if game.page.is_closed() or not game.browser.is_connected():
                            reason = "browser_closed"
                            break
                        if controller.mode == "stopped":
                            break
                        if games and controller.mode == "error":
                            raise RuntimeError(controller.message)
                        if games and len(controller.results) >= games:
                            reason = "games_completed"
                            break
                        if games and controller.mode in ("won", "over"):
                            server.enqueue({"action": "new"})
                            server.enqueue({"action": "play"})
                        if controller.moves >= max_moves and controller.mode == "playing":
                            reason = "move_limit"
                            break
                        if max_seconds and monotonic() - started > max_seconds:
                            reason = "time_limit"
                            break
                        try:
                            game.page.wait_for_timeout(10)
                        except PlaywrightError:
                            if game.page.is_closed() or not game.browser.is_connected():
                                reason = "browser_closed"
                                break
                            raise
                    if not game.page.is_closed():
                        try:
                            # The original win/loss overlay delays its fade-in by 1.2 seconds.
                            game.page.wait_for_timeout(2200 if controller.state.terminated else 250)
                            game.page.screenshot(path=str(output / "spectator.png"), full_page=True)
                        except PlaywrightError:
                            if not game.page.is_closed():
                                raise
                            reason = "browser_closed"
        except KeyboardInterrupt:
            reason = "keyboard_interrupt"
        except Exception as exc:
            reason = "error"
            failure = exc
            summary["error"] = str(exc)
        finally:
            if controller:
                summary["results"] = controller.results
                summary["last_mode"] = controller.mode
                summary["last_moves"] = controller.moves
            summary["reason"] = reason
            summary["wall_seconds"] = monotonic() - started
            summary["model_file_unchanged"] = (
                hashlib.sha256(model.read_bytes()).hexdigest() == checksum
            )
            summary["weights_unchanged"] = (
                hashlib.sha256(inference.model.weights.tobytes()).hexdigest() == weights_before
            )
            survivors = []
            if game:
                for pid, created in game.owned_processes:
                    try:
                        if psutil.Process(pid).create_time() == created:
                            survivors.append(pid)
                    except psutil.Error:
                        pass
            summary["owned_processes_remaining"] = survivors
            if server:
                with socket.socket() as connection:
                    summary["server_closed"] = (
                        connection.connect_ex(("127.0.0.1", server.http.server_port)) != 0
                    )
            with (output / "summary.json").open("x", encoding="utf-8") as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
            print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    if failure:
        raise failure
    if (
        survivors
        or not summary["model_file_unchanged"]
        or not summary["weights_unchanged"]
        or summary.get("server_closed") is not True
    ):
        raise RuntimeError("Resource/model integrity check failed")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--fast-render",
        action="store_true",
        help="Disable visual tile animations only, for operational automation checks",
    )
    parser.add_argument(
        "--games", type=int, default=0, help="0: interactive; 1..10: autoplay then close"
    )
    parser.add_argument("--interval-ms", type=int, default=300)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--max-moves", type=int, default=2000)
    parser.add_argument("--policy-seed", type=int, default=2_000_000_000)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
