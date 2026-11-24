"""Exclusive Phase 6.20 evidence, historical hashes and bounded subprocesses."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path("artifacts/phase620")
RUN = Path("runs/phase620")
BASE = "defe953c01dec97d2a963f470f3a47a77041054c"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def historical_paths():
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE], text=True
    ).splitlines()
    paths = {Path(p) for p in tracked}
    for directory in ("runs", "artifacts", "models", "checkpoints", "logs", "data"):
        if not Path(directory).exists():
            continue
        for path in Path(directory).rglob("*"):
            if path.is_file() and not any(part == "phase620" for part in path.parts):
                paths.add(path)
    return sorted(paths)


def snapshot():
    RUN.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "session.json", {"start_epoch": time.time(), "baseline": BASE})
    total = count = 0
    with (RUN / "historical-before.jsonl").open("x", encoding="utf-8") as handle:
        for path in historical_paths():
            size = path.stat().st_size
            handle.write(json.dumps([path.as_posix(), size, digest(path)]) + "\n")
            total += size
            count += 1
    write_json(
        ROOT / "historical-before.json",
        {
            "files": count,
            "bytes": total,
            "manifest": str(RUN / "historical-before.jsonl"),
            "manifest_sha256": digest(RUN / "historical-before.jsonl"),
        },
    )
    print(f"historical files={count} bytes={total}", flush=True)


def verify():
    count = total = 0
    with (RUN / "historical-before.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            name, size, expected = json.loads(line)
            path = Path(name)
            if path.stat().st_size != size or digest(path) != expected:
                raise ValueError(f"Historical asset changed: {name}")
            count += 1
            total += size
    write_json(
        ROOT / "historical-after.json",
        {
            "files_verified": count,
            "bytes": total,
            "all_unchanged": True,
            "manifest_sha256": digest(RUN / "historical-before.jsonl"),
        },
    )
    print(f"unchanged files={count} bytes={total}", flush=True)


def run(label, command):
    session = json.loads((ROOT / "session.json").read_text())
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
    started = time.monotonic()
    peak = 0
    reason = None
    with (RUN / f"{label}.txt").open("x", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
        proc = psutil.Process(process.pid)
        try:
            while process.poll() is None:
                members = [proc] + proc.children(recursive=True)
                rss = 0
                for member in members:
                    try:
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                if rss > 1024**3:
                    reason = "RSS > 1 GiB"
                if time.time() - session["start_epoch"] > 6900:
                    reason = "Phase elapsed > 6900 seconds"
                size = sum(
                    p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
                )
                if size > 1900000000:
                    reason = "Phase artifacts > 1.9 GB"
                if reason:
                    for member in reversed(members):
                        try:
                            member.kill()
                        except psutil.NoSuchProcess:
                            pass
                    raise RuntimeError(reason)
                time.sleep(0.25)
        finally:
            code = process.wait()
            write_json(
                ROOT / f"{label}-resources.json",
                {
                    "command": command,
                    "returncode": code,
                    "stop_reason": reason,
                    "seconds": time.monotonic() - started,
                    "peak_tree_rss_bytes": peak,
                    "compute_threads": 1,
                    "sample_interval_seconds": 0.25,
                },
            )
    print((RUN / f"{label}.txt").read_text(encoding="utf-8"), flush=True)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot()
    elif sys.argv[1] == "verify":
        verify()
    else:
        run(sys.argv[1], sys.argv[2:])
