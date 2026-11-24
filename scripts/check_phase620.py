"""Run the full pytest collection in isolated file processes under the guard."""

import subprocess
import sys
import xml.etree.ElementTree as ET

from scripts.phase620_guard import ROOT, RUN, write_json


def main():
    label = sys.argv[1]
    target = RUN / label
    target.mkdir(exist_ok=False)
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    files = sorted(__import__("pathlib").Path("tests").glob("test_*.py"))
    for path in files:
        xml = target / f"{path.stem}.xml"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(path), f"--junitxml={xml}"], check=False
        )
        if result.returncode:
            raise SystemExit(result.returncode)
        for suite in ET.parse(xml).getroot().iter("testsuite"):
            for key in totals:
                totals[key] += int(suite.attrib.get(key, 0))
        print(f"verified {path}: cumulative={totals}", flush=True)
    write_json(
        ROOT / f"{label}-tests.json",
        {**totals, "files": len(files), "isolation": "one pytest process per file"},
    )


if __name__ == "__main__":
    main()
