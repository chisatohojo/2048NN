"""Verify inherited manifests and the complete frozen Phase 7.14 inventory."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase620_guard import digest

old = Path("artifacts/phase711")
out = Path("artifacts/phase715")
last = Path("artifacts/phase714")
addition = Path("artifacts/phase713")
prior = Path("artifacts/phase712")
meta = json.loads((old / "protection-after.json").read_bytes())
groups = [
    (
        Path("runs/phase70/historical-before.jsonl"),
        130902,
        json.loads(Path("artifacts/phase70/historical-before.json").read_bytes())[
            "manifest_sha256"
        ],
    ),
    (Path("artifacts/phase79/prior-manifest.jsonl"), 335835, meta["prior_manifest_sha256"]),
    (
        Path("artifacts/phase710/phase79-manifest.jsonl"),
        110722,
        json.loads(Path("artifacts/phase710/protection-after.json").read_bytes())[
            "phase79_manifest_sha256"
        ],
    ),
    (old / "phase710-manifest.jsonl", 8175, meta["phase710_manifest_sha256"]),
]
phase712 = json.loads((prior / "protection-after.json").read_bytes())
groups.append(
    (prior / "phase711-manifest.jsonl", phase712["phase711"], phase712["phase711_manifest_sha256"])
)
meta713 = json.loads((addition / "protection-after.json").read_bytes())
groups.append(
    (addition / "phase712-manifest.jsonl", meta713["phase712"], meta713["phase712_manifest_sha256"])
)
meta714 = json.loads((last / "protection-after.json").read_bytes())
groups.append(
    (last / "phase713-manifest.jsonl", meta714["phase713"], meta714["phase713_manifest_sha256"])
)
current = out / "phase714-manifest.jsonl"


def check(row):
    name, size, checksum = row
    path = Path(name)
    if name == "README.md":
        actual = sha(path.read_bytes()[:size])
    else:
        if path.stat().st_size != size:
            raise ValueError(name)
        actual = digest(path)
    if actual != checksum:
        raise ValueError(name)


def check_shard(rows):
    for row in rows:
        check(row)


def verify(pool, manifest, expected):
    count = 0
    names = set() if manifest == current else None
    with manifest.open(encoding="utf-8") as stream:
        while chunk := list(islice(map(json.loads, stream), 512)):
            a = pool.submit(check_shard, chunk[::2])
            b = pool.submit(check_shard, chunk[1::2])
            a.result()
            b.result()
            if names is not None:
                names.update(row[0] for row in chunk)
            count += len(chunk)
            if count // 10000 != (count - len(chunk)) // 10000:
                print(manifest.name, count, flush=True)
    if count != expected:
        raise ValueError((manifest, count))
    return names


def snapshot(paths):
    return [(p.as_posix(), p.stat().st_size, digest(p)) for p in paths]


def main():
    [phase] = sys.argv[1:]
    if phase not in {"before", "after"}:
        raise ValueError(phase)
    paths = sorted(
        p
        for base in ("runs", "artifacts")
        for p in Path(base, "phase714").rglob("*")
        if p.is_file()
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        for manifest, count, expected in groups:
            if digest(manifest) != expected:
                raise ValueError(manifest)
            verify(pool, manifest, count)
        if phase == "before":
            with current.open("x", encoding="utf-8", newline="\n") as stream:
                for offset in range(0, len(paths), 512):
                    chunk = paths[offset : offset + 512]
                    a = pool.submit(snapshot, chunk[::2])
                    b = pool.submit(snapshot, chunk[1::2])
                    for row in sorted(a.result() + b.result()):
                        stream.write(json.dumps(row) + "\n")
        else:
            baseline = json.loads((out / "protection-before.json").read_bytes())
            if digest(current) != baseline["phase714_manifest_sha256"]:
                raise ValueError("Phase 7.14 preflight manifest changed")
            if verify(pool, current, len(paths)) != {p.as_posix() for p in paths}:
                raise ValueError("Phase 7.14 inventory differs")
    write_json(
        out / f"protection-{phase}.json",
        {
            "previous": sum(row[1] for row in groups),
            "phase714": len(paths),
            "files": sum(row[1] for row in groups) + len(paths),
            "phase714_manifest_sha256": digest(current),
            "unchanged": True,
        },
    )


if __name__ == "__main__":
    main()
