"""Full repository quality checks in new, non-overwriting repair record paths."""

import shutil
import sys
from pathlib import Path

from scripts import verify_cinema as verify


def main():
    verify.ROOT = Path("artifacts/cinema-fix")
    verify.RUN = Path("runs/cinema/fix-validation")
    verify.BASE = "7ca34b3098ed0bba6382c7dd07ac7876b472dab3"
    baseline = verify.ROOT / "baseline-nodeids.json"
    if not baseline.exists():
        shutil.copyfile("artifacts/cinema/baseline-nodeids.json", baseline)
    if sys.argv[1] == "tests":
        verify.tests()
    else:
        verify.quality("-repair")


if __name__ == "__main__":
    main()
