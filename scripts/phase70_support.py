"""Read-only Phase 7.0 inventory and bounded verification; no learning or gameplay."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from scripts.phase620_guard import digest

BASE = "f459cda3d69567399f20ea5fb36298972abe8e36"
ROOT = Path("artifacts/phase70")
RUN = Path("runs/phase70")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def budget():
    info = json.loads((ROOT / "session.json").read_text())
    elapsed = time.time() - info["start_epoch"]
    if elapsed > 6900:
        raise RuntimeError("Cumulative Phase 7.0 6900-second cutoff; no reset on resume")
    return elapsed


def paths():
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE], text=True
    ).splitlines()
    found = {Path(p) for p in names}
    for name in ("runs", "artifacts", "models", "checkpoints", "logs", "data"):
        if Path(name).exists():
            found.update(
                p for p in Path(name).rglob("*") if p.is_file() and "phase70" not in p.parts
            )
    return sorted(found)


def snapshot():
    previous = {}
    old = Path("runs/phase621/historical-before.jsonl")
    old_meta = json.loads(Path("artifacts/phase621/historical-before.json").read_text())
    if digest(old) != old_meta["manifest_sha256"]:
        raise ValueError("Previous historical manifest changed")
    for raw in old.read_text().splitlines():
        name, size, sha = json.loads(raw)
        previous[name] = (size, sha)
    count = size_sum = checked = 0
    with (RUN / "historical-before.jsonl").open("x", encoding="utf-8", newline="\n") as h:
        for p in paths():
            name, size, sha = p.as_posix(), p.stat().st_size, digest(p)
            if name in previous:
                if previous[name] != (size, sha):
                    raise ValueError(f"Prior protected asset changed: {name}")
                checked += 1
            h.write(json.dumps([name, size, sha]) + "\n")
            count += 1
            size_sum += size
            if count % 10000 == 0:
                budget()
                print(f"protected={count}", flush=True)
    if checked != len(previous):
        raise ValueError("Missing historical asset")
    write_json(
        ROOT / "historical-before.json",
        {
            "files": count,
            "bytes": size_sum,
            "previous_111544_verified": checked,
            "manifest_sha256": digest(RUN / "historical-before.jsonl"),
        },
    )


def verify():
    count = size_sum = 0
    with (RUN / "historical-before.jsonl").open(encoding="utf-8") as h:
        for raw in h:
            name, size, sha = json.loads(raw)
            p = Path(name)
            if p.stat().st_size != size or digest(p) != sha:
                raise ValueError(f"Historical asset changed: {name}")
            count += 1
            size_sum += size
            if count % 10000 == 0:
                budget()
                print(f"verified={count}", flush=True)
    write_json(
        ROOT / "historical-after.json",
        {
            "files_verified": count,
            "bytes": size_sum,
            "all_unchanged": True,
            "manifest_sha256": digest(RUN / "historical-before.jsonl"),
        },
    )


def guard(label, command):
    env = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env["NUMBA_CACHE_DIR"] = str((RUN / "numba-cache").resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    affinity = psutil.Process().cpu_affinity()[:2]
    psutil.Process().cpu_affinity(affinity)
    peak = 0
    reason = None
    started = last_size = time.monotonic()
    with (RUN / f"{label}.txt").open("x", encoding="utf-8", newline="\n") as h:
        p = subprocess.Popen(command, stdout=h, stderr=subprocess.STDOUT, env=env)
        process = psutil.Process(p.pid)
        try:
            while p.poll() is None:
                family = [process] + process.children(recursive=True)
                rss = 0
                for member in family:
                    try:
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                if rss > 1024**3:
                    reason = "Process tree RSS > 1 GiB"
                try:
                    budget()
                except RuntimeError as exc:
                    reason = str(exc)
                if time.monotonic() - last_size > 10:
                    size = sum(
                        f.stat().st_size
                        for root in (ROOT, RUN)
                        for f in root.rglob("*")
                        if f.is_file()
                    )
                    if size > 1900000000:
                        reason = "New artifacts > 1.9 GB"
                    last_size = time.monotonic()
                if reason:
                    for member in reversed(family):
                        try:
                            member.kill()
                        except psutil.NoSuchProcess:
                            pass
                    raise RuntimeError(reason)
                time.sleep(0.25)
        finally:
            code = p.wait()
            write_json(
                ROOT / f"{label}-resources.json",
                {
                    "returncode": code,
                    "seconds": time.monotonic() - started,
                    "peak_tree_rss_bytes": peak,
                    "stop_reason": reason,
                    "numeric_threads": 1,
                    "cpu_affinity": affinity,
                    "rss_interval_seconds": 0.25,
                    "artifact_check_interval_seconds": 10,
                },
            )
    print(f"{label}: exit={code}; log={RUN / (label + '.txt')}", flush=True)
    if code:
        print((RUN / f"{label}.txt").read_text(encoding="utf-8")[-5000:])
        raise SystemExit(code)


if __name__ == "__main__":
    if sys.argv[1] == "session":
        RUN.mkdir(parents=True, exist_ok=True)
        write_json(
            ROOT / "session.json",
            {
                "baseline": BASE,
                "start_epoch": time.time(),
                "scope": "freeze, public research, hardware inventory, design; no learning/rollout",
            },
        )
    elif sys.argv[1] == "snapshot":
        snapshot()
    elif sys.argv[1] == "verify":
        verify()
    else:
        guard(sys.argv[1], sys.argv[2:])
