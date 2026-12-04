"""Add SHA-256 coverage for baseline tracked files outside historical manifests."""

import json
import subprocess
import sys
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase715_protection import groups
from scripts.phase719_guard import BASE, ROOT


def main(stage):
    manifest = ROOT / "additional-baseline-manifest.jsonl"
    metadata = ROOT / "additional-baseline-before.json"
    if stage == "before":
        names = set(
            subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", BASE], text=True
            ).splitlines()
        )
        manifests = [p for p, _, _ in groups]
        manifests += [
            Path(f"artifacts/phase{i}/phase{i - 1}-manifest.jsonl") for i in (715, 716, 717, 718)
        ]
        for path in manifests:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    names.discard(json.loads(line)[0])
        names = {n for n in names if not n.startswith(("runs/phase718/", "artifacts/phase718/"))}
        with manifest.open("x", encoding="utf-8", newline="\n") as stream:
            for name in sorted(names):
                path = Path(name)
                stream.write(json.dumps([name, path.stat().st_size, digest(path)]) + "\n")
        count = len(names)
    else:
        assert stage == "after"
        prior = json.loads(metadata.read_bytes())
        assert digest(manifest) == prior["manifest_sha256"]
        count = 0
        for line in manifest.read_text(encoding="utf-8").splitlines():
            name, size, checksum = json.loads(line)
            path = Path(name)
            assert path.stat().st_size == size and digest(path) == checksum, name
            count += 1
        assert count == prior["files"]
    write_json(
        ROOT / f"additional-baseline-{stage}.json",
        {
            "baseline": BASE,
            "files": count,
            "manifest_sha256": digest(manifest),
            "unchanged": True,
        },
    )


if __name__ == "__main__":
    main(sys.argv[1])
