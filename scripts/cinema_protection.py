"""Full inherited SHA verification and complete Phase 7.35 runtime snapshot."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.cinema_guard import BASE, ROOT
from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase715_protection import snapshot, verify
from scripts.phase721_protection import inherited_groups


def main(stage):
    groups = inherited_groups()
    for name, meta, key in (
        ("phase719-and-sources-manifest.jsonl", "protection-before.json", "phase719_and_sources"),
        ("phase720-runtime-manifest.jsonl", "phase720-before.json", "files"),
    ):
        folder = Path("artifacts/phase721")
        row = json.loads((folder / meta).read_bytes())
        groups.append((folder / name, row[key], row["manifest_sha256"]))
    last = Path("artifacts/phase722")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase721-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase723")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase722-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase724")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase723-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase725")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase724-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase726")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase725-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase727")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase726-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase728")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase727-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase729")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase728-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase730")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase729-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase731")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase730-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase732")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase731-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase733")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase732-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase734")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase733-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    last = Path("artifacts/phase735")
    meta = json.loads((last / "protection-after.json").read_bytes())
    groups.append(
        (last / "phase734-manifest.jsonl", meta["additional_files"], meta["manifest_sha256"])
    )
    covered = set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path, count, checksum in groups:
            assert digest(path) == checksum
            verify(pool, path, count)
            covered.update(json.loads(s)[0] for s in path.read_text().splitlines())
        names = set(
            subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", BASE], text=True
            ).splitlines()
        )
        names.update(
            p.as_posix()
            for base in ("runs", "artifacts")
            for p in Path(base, "phase735").rglob("*")
            if p.is_file()
        )
        paths = sorted(Path(n) for n in names - covered)
        manifest = ROOT / "phase735-manifest.jsonl"
        if stage == "before":
            with manifest.open("x", encoding="utf-8", newline="\n") as stream:
                for offset in range(0, len(paths), 512):
                    for row in snapshot(paths[offset : offset + 512]):
                        stream.write(json.dumps(row) + "\n")
        else:
            assert (
                digest(manifest)
                == json.loads((ROOT / "protection-before.json").read_bytes())["manifest_sha256"]
            )
            verify(pool, manifest, len(paths))
    from scripts.phase613r_store import sha

    original = (ROOT / "README-baseline.md").read_bytes()
    assert Path("README.md").read_bytes().startswith(original)
    full_readme = sha(original)
    assert (
        full_readme
        == json.loads(Path("artifacts/phase721/protection-before.json").read_bytes())[
            "readme_full_sha256"
        ]
    )
    write_json(
        ROOT / f"protection-{stage}.json",
        {
            "unique_files": len(covered | names),
            "additional_files": len(paths),
            "manifest_sha256": digest(manifest),
            "unchanged": True,
        },
    )


if __name__ == "__main__":
    main(sys.argv[1])
