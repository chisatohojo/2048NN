"""Phase-local immutable evidence, resource limits, and historical protection."""

import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import psutil

from scripts.phase620_guard import digest

BASE = "85288f5d3a16531ea5d288626a77fe572df0a63b"
ROOT = Path("artifacts/phase621")
RUN = Path("runs/phase621")
EVAL_START = 321000000000000
TECH_START = 320100000000000
GATE_SEED = 320000000000000
BOOTSTRAP_SEED = 322000000000000


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def session():
    RUN.mkdir(parents=True, exist_ok=True)
    write_json(
        ROOT / "session.json",
        {"baseline": BASE, "start_epoch": time.time(), "deadline_seconds": 6900},
    )


def check_budget():
    s = json.loads((ROOT / "session.json").read_text())
    elapsed = time.time() - s["start_epoch"]
    if elapsed > s["deadline_seconds"]:
        raise RuntimeError("Cumulative phase deadline; never reset on resume")
    if psutil.Process().memory_info().rss > 1024**3:
        raise RuntimeError("RSS limit")
    return elapsed


def historical_paths():
    paths = {
        Path(p)
        for p in subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", BASE], text=True
        ).splitlines()
    }
    for name in ("runs", "artifacts", "models", "checkpoints", "logs", "data"):
        if Path(name).exists():
            paths.update(
                p for p in Path(name).rglob("*") if p.is_file() and "phase621" not in p.parts
            )
    return sorted(paths)


def collision_scan(path):
    """Conservative numeric-token check, including JSON and NPZ/SB3 metadata."""
    pattern = rb"(?<![A-Za-z0-9.])[0-9][0-9_]{11,}(?![A-Za-z0-9.])"

    def inspect(raw):
        for token in re.findall(pattern, raw):
            value = int(token.replace(b"_", b""))
            if GATE_SEED <= value <= BOOTSTRAP_SEED + 1000000:
                raise ValueError(f"Reserved new seed domain appears in historical file: {path}")

    if path.suffix.lower() in {
        ".json",
        ".jsonl",
        ".data",
        ".py",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".txt",
        ".csv",
        ".log",
    }:
        with path.open("rb") as handle:
            carry = b""
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                inspect(carry + chunk)
                carry = chunk[-128:]
        return True
    if path.suffix.lower() in {".npz", ".zip"}:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith("metadata.npy"):
                    import io

                    import numpy as np

                    metadata = np.lib.format.read_array(
                        io.BytesIO(archive.read(name)), allow_pickle=False
                    )
                    inspect(str(metadata).encode())
                elif name in ("data", "metadata.json", "config.json"):
                    inspect(archive.read(name))
        return True
    return False


def snapshot():
    old_manifest = Path("runs/phase620/historical-before.jsonl")
    old_info = json.loads(Path("artifacts/phase620/historical-before.json").read_text())
    if digest(old_manifest) != old_info["manifest_sha256"]:
        raise ValueError("Phase 6.20 original 111154-file manifest changed")
    old = {}
    for raw in old_manifest.read_text().splitlines():
        name, size, sha = json.loads(raw)
        old[name] = (size, sha)
    count = total = scanned = old_verified = 0
    with (RUN / "historical-before.jsonl").open("x", encoding="utf-8", newline="\n") as h:
        for path in historical_paths():
            size, sha = path.stat().st_size, digest(path)
            name = path.as_posix()
            if name in old:
                if old[name] != (size, sha):
                    raise ValueError(f"Original protected file changed: {name}")
                old_verified += 1
            h.write(json.dumps([name, size, sha]) + "\n")
            scanned += collision_scan(path)
            count += 1
            total += size
            if count % 5000 == 0:
                check_budget()
                print(f"protected={count}", flush=True)
    if old_verified != 111154 or old_verified != len(old):
        raise ValueError("Original protection manifest incomplete")
    write_json(
        ROOT / "historical-before.json",
        {
            "files": count,
            "bytes": total,
            "original_111154_verified": old_verified,
            "seed_metadata_files_scanned": scanned,
            "reserved_seed_domain": [GATE_SEED, BOOTSTRAP_SEED + 1000000],
            "collisions": 0,
            "scan": "Numeric tokens in historical source/config/log/data and NPZ/SB3 JSON "
            "metadata; no weight deserialization. Domains exceed historical registered domains.",
            "manifest_sha256": digest(RUN / "historical-before.jsonl"),
        },
    )


def verify_history():
    count = total = 0
    with (RUN / "historical-before.jsonl").open(encoding="utf-8") as h:
        for raw in h:
            name, size, sha = json.loads(raw)
            path = Path(name)
            if path.stat().st_size != size or digest(path) != sha:
                raise ValueError(f"Historical asset changed: {name}")
            count += 1
            total += size
            if count % 5000 == 0:
                check_budget()
    write_json(
        ROOT / "historical-after.json",
        {
            "files_verified": count,
            "bytes": total,
            "all_unchanged": True,
            "manifest_sha256": digest(RUN / "historical-before.jsonl"),
        },
    )
    print(f"unchanged={count}", flush=True)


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
    # All guarded jobs share the same two logical CPUs; numeric libraries use one thread.
    allowed = psutil.Process().cpu_affinity()[:2]
    psutil.Process().cpu_affinity(allowed)
    peak = 0
    reason = None
    started = time.monotonic()
    with (RUN / f"{label}.txt").open("x", encoding="utf-8", newline="\n") as h:
        p = subprocess.Popen(command, stdout=h, stderr=subprocess.STDOUT, env=env)
        proc = psutil.Process(p.pid)
        try:
            while p.poll() is None:
                members = [proc] + proc.children(recursive=True)
                rss = 0
                for member in members:
                    try:
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                if rss > 1024**3:
                    reason = "Process tree RSS > 1 GiB"
                try:
                    check_budget()
                except RuntimeError as exc:
                    reason = str(exc)
                size = sum(
                    f.stat().st_size for root in (ROOT, RUN) for f in root.rglob("*") if f.is_file()
                )
                if size > 1900000000:
                    reason = "New phase artifacts > 1.9 GB"
                if reason:
                    for member in reversed(members):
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
                    "stop_reason": reason,
                    "seconds": time.monotonic() - started,
                    "peak_tree_rss_bytes": peak,
                    "numeric_threads": 1,
                    "allowed_logical_cpus": allowed,
                    "sample_interval_seconds": 0.25,
                },
            )
    # Keep lengthy pytest logs out of the tool output.
    print(f"{label}: exit={code}, peak_rss={peak}, log={RUN / (label + '.txt')}", flush=True)
    if code:
        print((RUN / f"{label}.txt").read_text(encoding="utf-8")[-6000:])
        raise SystemExit(code)


if __name__ == "__main__":
    if sys.argv[1] == "session":
        session()
    elif sys.argv[1] == "snapshot":
        snapshot()
    elif sys.argv[1] == "verify-history":
        verify_history()
    else:
        guard(sys.argv[1], sys.argv[2:])
