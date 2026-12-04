"""Extend every inherited SHA-256 check through frozen Phase 7.18 assets."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase715_protection import groups, snapshot, verify
from scripts.phase718_protection import read
from scripts.phase719_guard import ROOT


def protect(stage):
    if stage not in {"before", "after"}:
        raise ValueError(stage)
    inherited = list(groups)
    for index in (715, 716, 717, 718):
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
        for p in Path(base, "phase718").rglob("*")
        if p.is_file()
    )
    manifest = ROOT / "phase718-manifest.jsonl"
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path, count, checksum in inherited:
            if digest(path) != checksum:
                raise ValueError(path)
            verify(pool, path, count)
        if stage == "before":
            with manifest.open("x", encoding="utf-8", newline="\n") as stream:
                for offset in range(0, len(paths), 512):
                    chunk = paths[offset : offset + 512]
                    a = pool.submit(snapshot, chunk[::2])
                    b = pool.submit(snapshot, chunk[1::2])
                    for row in sorted(a.result() + b.result()):
                        stream.write(json.dumps(row) + "\n")
        else:
            if digest(manifest) != read(ROOT / "protection-before.json")["manifest_sha256"]:
                raise ValueError("Phase 7.18 manifest changed")
            verify(pool, manifest, len(paths))
            names = {json.loads(line)[0] for line in manifest.read_text().splitlines()}
            if names != {p.as_posix() for p in paths}:
                raise ValueError("Phase 7.18 inventory changed")
    write_json(
        ROOT / f"protection-{stage}.json",
        {
            "inherited": meta["files"],
            "phase718": len(paths),
            "files": meta["files"] + len(paths),
            "manifest_sha256": digest(manifest),
            "unchanged": True,
        },
    )


if __name__ == "__main__":
    protect(sys.argv[1])
