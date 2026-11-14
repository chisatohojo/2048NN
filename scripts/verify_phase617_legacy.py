"""Run legacy verifier without overwriting its exclusive-create evidence."""

import json
from pathlib import Path

from scripts import verify_phase616r


def main():
    legacy = Path("artifacts/phase616r/verification.json")
    target = Path("artifacts/phase617/legacy-verification.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    original_open = Path.open

    def redirect(self, mode="r", *args, **kwargs):
        if self == legacy and mode == "x":
            return original_open(target, mode, *args, **kwargs)
        return original_open(self, mode, *args, **kwargs)

    Path.open = redirect
    try:
        verify_phase616r.main()
    finally:
        Path.open = original_open
    if json.loads(legacy.read_text()) != json.loads(target.read_text()):
        raise ValueError("Recomputed verification differs from preserved evidence")
    print("Legacy verification matches preserved evidence")


if __name__ == "__main__":
    main()
