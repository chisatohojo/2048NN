"""Monitor the long study without repeated uncached per-file stat calls."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from scripts.phase70_support import write_json

ROOT = Path("runs/phase78")
ARTIFACTS = Path("artifacts/phase78")
BASE = "e26d14957798f40f038a29b99914c6753f80d64a"


def bytes_used(*roots):
    total = 0
    todo = list(roots)
    while todo:
        with os.scandir(todo.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    todo.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
    return total


def phase_start():
    record = json.loads((ARTIFACTS / "session.json").read_bytes())
    if record["baseline"] != BASE:
        raise ValueError("Invalid phase clock")
    return record["start_epoch"]


def monitor(label, command):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["NUMBA_CACHE_DIR"] = str((ROOT / "numba-cache").resolve())
    for runtime in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR"):
        env[runtime + "_NUM_THREADS"] = "1"
    process = psutil.Process()
    affinity = process.cpu_affinity()[:2]
    process.cpu_affinity(affinity)
    phase_epoch = phase_start()
    started = time.monotonic()
    peak = 0
    reason = None
    epoch = None
    with (ROOT / f"{label}.txt").open("x", encoding="utf-8", newline="\n") as h:
        child = subprocess.Popen(command, stdout=h, stderr=subprocess.STDOUT, env=env)
        watcher = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                family = [watcher, *watcher.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            rss = 0
            for member in family:
                try:
                    rss += member.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, rss)
            if rss > 1024**3:
                reason = "Process tree RSS > 1 GiB"
            if time.time() - phase_epoch >= 6900:
                reason = "Whole-phase soft limit"
            clock = ROOT / "registration.json"
            if epoch is None and clock.exists():
                try:
                    epoch = json.loads(clock.read_bytes())["epoch"]
                except json.JSONDecodeError:
                    pass  # The sole owner may be writing the initial registration.
            if epoch is not None and time.time() - epoch >= 1800:
                reason = "Hard cumulative study limit"
            if reason:
                for member in reversed(family):
                    try:
                        member.kill()
                    except psutil.NoSuchProcess:
                        pass
                break
            time.sleep(0.25)
        code = child.wait()
    write_json(
        ARTIFACTS / f"{label}-resources.json",
        {
            "returncode": code,
            "seconds": time.monotonic() - started,
            "peak_tree_rss_bytes": peak,
            "stop_reason": reason,
            "numeric_threads": 1,
            "cpu_affinity": affinity,
        },
    )
    if code:
        print((ROOT / f"{label}.txt").read_text(encoding="utf-8")[-3000:], flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(monitor(sys.argv[1], sys.argv[2:]))
