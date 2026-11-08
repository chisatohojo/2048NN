"""Record read-only legacy hashes and installed versions before a fresh Phase 1.4 run."""

import argparse
from importlib.metadata import distributions
from pathlib import Path

from learning_2048_phase14.protocol import sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase14"))
    args = parser.parse_args()
    root = args.root.resolve()
    if (root / "legacy-inventory.json").exists():
        raise FileExistsError("Existing inventory is protected; use a fresh --root")
    root.mkdir(parents=True, exist_ok=True)
    inventory = {
        p.as_posix(): sha(p)
        for parent in (Path("runs"), Path("artifacts"))
        for p in sorted(parent.rglob("*"))
        if p.is_file() and not p.resolve().is_relative_to(root)
    }
    write_json(root / "legacy-inventory.json", inventory)
    write_json(
        root / "packages-before.json", {d.metadata["Name"]: d.version for d in distributions()}
    )
    print(f"Protected {len(inventory)} previous files; wrote inventory under {root}")


if __name__ == "__main__":
    main()
