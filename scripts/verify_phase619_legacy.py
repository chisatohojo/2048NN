"""Check the original protected Phase 6.16R inputs without replacing evidence."""

import json
from pathlib import Path

from scripts import verify_phase616r


def main():
    old = Path("artifacts/phase616r/verification.json")
    target = Path("artifacts/phase619/legacy-verification.json")
    original = Path.open

    def redirect(self, mode="r", *args, **kwargs):
        if self == old and mode == "x":
            return original(target, mode, *args, **kwargs)
        return original(self, mode, *args, **kwargs)

    Path.open = redirect
    try:
        verify_phase616r.main()
    finally:
        Path.open = original
    if json.loads(old.read_text()) != json.loads(target.read_text()):
        raise ValueError("Legacy evidence differs")
    print("Legacy evidence matches")


if __name__ == "__main__":
    main()
