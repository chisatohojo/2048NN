"""All inherited assets, the entire preceding phase and uncovered baseline sources."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase715_protection import groups, snapshot, verify
from scripts.phase721_guard import BASE, ROOT


def read(path):
    return json.loads(path.read_bytes())


def inherited_groups():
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
        assert sum(n for _, n, _ in inherited) == meta["files"] and meta["unchanged"]
    folder = Path("artifacts/phase719")
    meta = read(folder / "protection-after.json")
    inherited.append(
        (folder / "phase718-manifest.jsonl", meta["phase718"], meta["manifest_sha256"])
    )
    assert sum(n for _, n, _ in inherited) == meta["files"]
    extra = read(folder / "additional-baseline-after.json")
    inherited.append(
        (folder / "additional-baseline-manifest.jsonl", extra["files"], extra["manifest_sha256"])
    )
    assert (
        sum(n for _, n, _ in inherited)
        == read(folder / "closure.json")["protected_files"]
        == 623268
    )
    folder = Path("artifacts/phase720")
    meta = read(folder / "protection-after.json")
    inherited.append(
        (
            folder / "phase719-and-sources-manifest.jsonl",
            meta["phase719_and_sources"],
            meta["manifest_sha256"],
        )
    )
    assert sum(n for _, n, _ in inherited) == meta["files"] == 624450
    return inherited


def additions(inherited):
    names = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", BASE], text=True
        ).splitlines()
    )
    for manifest, _, _ in inherited:
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                names.discard(json.loads(line)[0])
    paths = {Path(n) for n in names}
    paths.update(
        p
        for base in ("runs", "artifacts")
        for p in Path(base, "phase719").rglob("*")
        if p.is_file()
    )
    return sorted(paths)


def protect(stage):
    assert stage in {"before", "after"}
    inherited = inherited_groups()
    paths = additions(inherited)
    manifest = ROOT / "phase719-and-sources-manifest.jsonl"
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path, count, expected in inherited:
            assert digest(path) == expected, path
            verify(pool, path, count)
        if stage == "before":
            with manifest.open("x", encoding="utf-8", newline="\n") as stream:
                for offset in range(0, len(paths), 512):
                    chunk = paths[offset : offset + 512]
                    a, b = pool.submit(snapshot, chunk[::2]), pool.submit(snapshot, chunk[1::2])
                    for row in sorted(a.result() + b.result()):
                        stream.write(json.dumps(row) + "\n")
        else:
            assert digest(manifest) == read(ROOT / "protection-before.json")["manifest_sha256"]
            verify(pool, manifest, len(paths))
            names = {json.loads(line)[0] for line in manifest.read_text().splitlines()}
            assert names == {p.as_posix() for p in paths}
    full_readme = digest(Path("README.md"))
    assert full_readme == read(Path("artifacts/phase719/readme-full-after.json"))["sha256"]
    write_json(
        ROOT / f"protection-{stage}.json",
        {
            "inherited": sum(n for _, n, _ in inherited),
            "phase719_and_sources": len(paths),
            "files": sum(n for _, n, _ in inherited) + len(paths),
            "manifest_sha256": digest(manifest),
            "readme_full_sha256": full_readme,
            "unchanged": True,
        },
    )


def phase720(stage):
    """Supplement inherited manifests with every preceding-phase runtime asset."""
    assert stage in {"before", "after"}
    names = set()
    for path in [
        *(p for p, _, _ in inherited_groups()),
        ROOT / "phase719-and-sources-manifest.jsonl",
    ]:
        with path.open(encoding="utf-8") as stream:
            names.update(json.loads(line)[0] for line in stream)
    paths = sorted(
        p
        for base in ("runs", "artifacts")
        for p in Path(base, "phase720").rglob("*")
        if p.is_file() and p.as_posix() not in names
    )
    manifest = ROOT / "phase720-runtime-manifest.jsonl"
    with ThreadPoolExecutor(max_workers=2) as pool:
        if stage == "before":
            with manifest.open("x", encoding="utf-8", newline="\n") as stream:
                for offset in range(0, len(paths), 512):
                    chunk = paths[offset : offset + 512]
                    a, b = pool.submit(snapshot, chunk[::2]), pool.submit(snapshot, chunk[1::2])
                    for row in sorted(a.result() + b.result()):
                        stream.write(json.dumps(row) + "\n")
        else:
            assert digest(manifest) == read(ROOT / "phase720-before.json")["manifest_sha256"]
            verify(pool, manifest, len(paths))
            assert {json.loads(line)[0] for line in manifest.read_text().splitlines()} == {
                p.as_posix() for p in paths
            }
    write_json(
        ROOT / f"phase720-{stage}.json",
        {"files": len(paths), "manifest_sha256": digest(manifest), "unchanged": True},
    )


if __name__ == "__main__":
    if sys.argv[1].endswith("720"):
        phase720(sys.argv[1].removesuffix("720"))
    else:
        protect(sys.argv[1])
