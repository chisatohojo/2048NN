"""Verify inherited asset manifests and seal the full Phase 7.15 inventory."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase715_protection import check_shard, groups, snapshot, verify
from scripts.phase716_guard import ROOT


def read(path):
    return json.loads(path.read_bytes())


def protect(stage):
    if stage not in {"before", "after"}:
        raise ValueError(stage)
    previous = Path("artifacts/phase715")
    meta = read(previous / "protection-after.json")
    inherited = [
        *groups,
        (previous / "phase714-manifest.jsonl", meta["phase714"], meta["phase714_manifest_sha256"]),
    ]
    if sum(count for _, count, _ in inherited) != meta["files"] or not meta["unchanged"]:
        raise ValueError("Invalid Phase 7.15 protection record")
    paths = sorted(
        p
        for base in ("runs", "artifacts")
        for p in Path(base, "phase715").rglob("*")
        if p.is_file()
    )
    manifest = ROOT / "phase715-manifest.jsonl"
    with ThreadPoolExecutor(max_workers=2) as pool:
        for file, count, expected in inherited:
            if digest(file) != expected:
                raise ValueError(file)
            verify(pool, file, count)
        if stage == "before":
            with manifest.open("x", encoding="utf-8", newline="\n") as stream:
                for offset in range(0, len(paths), 512):
                    chunk = paths[offset : offset + 512]
                    left = pool.submit(snapshot, chunk[::2])
                    right = pool.submit(snapshot, chunk[1::2])
                    for row in sorted(left.result() + right.result()):
                        stream.write(json.dumps(row) + "\n")
        else:
            if (
                digest(manifest)
                != read(ROOT / "protection-before.json")["phase715_manifest_sha256"]
            ):
                raise ValueError("Phase 7.15 preflight manifest changed")
            names = []
            with manifest.open(encoding="utf-8") as stream:
                while chunk := list(islice(map(json.loads, stream), 512)):
                    left = pool.submit(check_shard, chunk[::2])
                    right = pool.submit(check_shard, chunk[1::2])
                    left.result()
                    right.result()
                    names.extend(row[0] for row in chunk)
            if len(names) != len(paths) or set(names) != {p.as_posix() for p in paths}:
                raise ValueError("Phase 7.15 inventory changed")
    write_json(
        ROOT / f"protection-{stage}.json",
        {
            "inherited": meta["files"],
            "phase715": len(paths),
            "files": meta["files"] + len(paths),
            "phase715_manifest_sha256": digest(manifest),
            "unchanged": True,
        },
    )


if __name__ == "__main__":
    protect(sys.argv[1])
