"""Read-only protected inventory verification for Phases 0 through 7.17."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase715_protection import check_shard, groups, snapshot, verify
from scripts.phase718_guard import ROOT


def read(path):
    return json.loads(path.read_bytes())


def protect(stage):
    if stage not in {"before", "after"}:
        raise ValueError(stage)
    inherited = list(groups)
    for index in (715, 716, 717):
        ending = index - 1
        folder = Path(f"artifacts/phase{index}")
        meta = read(folder / "protection-after.json")
        inherited.append(
            (
                folder / f"phase{ending}-manifest.jsonl",
                meta[f"phase{ending}"],
                meta[f"phase{ending}_manifest_sha256"],
            )
        )
        if sum(count for _, count, _ in inherited) != meta["files"] or not meta["unchanged"]:
            raise ValueError(folder)
    paths = sorted(
        p
        for base in ("runs", "artifacts")
        for p in Path(base, "phase717").rglob("*")
        if p.is_file()
    )
    manifest = ROOT / "phase717-manifest.jsonl"
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path, count, checksum in inherited:
            if digest(path) != checksum:
                raise ValueError(path)
            verify(pool, path, count)
        if stage == "before":
            with manifest.open("x", encoding="utf-8", newline="\n") as file:
                for offset in range(0, len(paths), 512):
                    chunk = paths[offset : offset + 512]
                    left = pool.submit(snapshot, chunk[::2])
                    right = pool.submit(snapshot, chunk[1::2])
                    for row in sorted(left.result() + right.result()):
                        file.write(json.dumps(row) + "\n")
        else:
            if (
                digest(manifest)
                != read(ROOT / "protection-before.json")["phase717_manifest_sha256"]
            ):
                raise ValueError("Phase 7.17 manifest changed")
            names = []
            with manifest.open(encoding="utf-8") as file:
                while chunk := list(islice(map(json.loads, file), 512)):
                    left = pool.submit(check_shard, chunk[::2])
                    right = pool.submit(check_shard, chunk[1::2])
                    left.result()
                    right.result()
                    names.extend(row[0] for row in chunk)
            if len(names) != len(paths) or set(names) != {p.as_posix() for p in paths}:
                raise ValueError("Phase 7.17 inventory changed")
    write_json(
        ROOT / f"protection-{stage}.json",
        {
            "inherited": meta["files"],
            "phase717": len(paths),
            "files": meta["files"] + len(paths),
            "phase717_manifest_sha256": digest(manifest),
            "unchanged": True,
        },
    )


if __name__ == "__main__":
    protect(sys.argv[1])
