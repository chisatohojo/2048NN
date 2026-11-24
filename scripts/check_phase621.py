"""Full pytest collection, isolated by file, with exact collected-node accounting."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.phase621_support import ROOT, RUN, write_json


def pytest_collection_finish(session):
    target = os.environ.get("PHASE621_COLLECTION_PATH")
    if target:
        write_json(Path(target), [item.nodeid for item in session.items])


def main():
    label = sys.argv[1]
    target = RUN / label
    target.mkdir(exist_ok=False)
    env = dict(os.environ)
    expected_path = target / "all-collected.json"
    env["PHASE621_COLLECTION_PATH"] = str(expected_path)
    subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "scripts.check_phase621"],
        env=env,
        check=True,
    )
    expected = json.loads(expected_path.read_text())
    files = sorted({node.split("::")[0] for node in expected})
    totals = dict.fromkeys(("tests", "failures", "errors", "skipped"), 0)
    actual = []
    for path in files:
        stem = Path(path).stem
        xml = target / f"{stem}.xml"
        ids = target / f"{stem}-collected.json"
        env["PHASE621_COLLECTION_PATH"] = str(ids)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                path,
                "-p",
                "scripts.check_phase621",
                f"--junitxml={xml}",
            ],
            env=env,
            check=True,
        )
        actual.extend(json.loads(ids.read_text()))
        for suite in ET.parse(xml).getroot().iter("testsuite"):
            for key in totals:
                totals[key] += int(suite.attrib.get(key, 0))
        print(f"verified {path}: cumulative={totals['tests']}", flush=True)
    if (
        len(set(actual)) != len(actual)
        or sorted(actual) != sorted(expected)
        or totals["tests"] != len(expected)
        or any(totals[k] for k in ("failures", "errors", "skipped"))
    ):
        raise ValueError("Test omissions, duplication, failure or skip")
    write_json(
        ROOT / f"{label}-tests.json",
        {
            **totals,
            "files": len(files),
            "collected_nodeids_exact_match": True,
            "duplicate_nodeids": 0,
            "omitted_nodeids": 0,
            "isolation": "one process per test file",
        },
    )


if __name__ == "__main__":
    main()
