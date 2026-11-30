"""Monitor the technical and formal experiment under persistent hard deadlines."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from scripts.phase70_support import write_json

ROOT = Path("runs/phase710")
ARTIFACTS = Path("artifacts/phase710")
BASE = "403a018923d945d98817b3a85d131fc035b59b80"


def phase_start():
    record = json.loads((ARTIFACTS / "session.json").read_bytes())
    if record["baseline"] != BASE:
        raise ValueError("Invalid phase clock")
    return record["start_epoch"]


def preflight_cost():
    unit = json.loads((ARTIFACTS / "unit-gate.json").read_bytes())["seconds"]
    earlier = json.loads((ARTIFACTS / "earlier-technical-cost.json").read_bytes())["seconds"]
    return unit + earlier


def monitor(label, command):
    if label not in {"technical", "study"}:
        raise ValueError("Unknown monitored execution stage")
    limits = json.loads(Path("configs/phase710-plan.json").read_bytes())["limits"]
    charged = preflight_cost()
    if label == "study":
        charged += json.loads((ARTIFACTS / "technical-resources.json").read_bytes())["seconds"]
    clock = ROOT / ("technical-clock.json" if label == "technical" else "registration.json")
    limit = limits["seconds"] if label == "study" else limits["tech_soft"]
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
            if rss > limits["rss"]:
                reason = "Process tree RSS > 1 GiB"
            if time.time() - phase_epoch >= limits["whole_soft"]:
                reason = "Whole-phase soft limit"
            if epoch is None and clock.exists():
                try:
                    epoch = json.loads(clock.read_bytes())["epoch"]
                except json.JSONDecodeError:
                    pass  # The sole owner may be writing the initial registration.
            current = time.monotonic() - started
            if epoch is not None:
                current = max(current, time.time() - epoch)
            if charged + current >= limit:
                reason = f"Hard cumulative {label} limit"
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
            "prior_seconds_charged": charged,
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
