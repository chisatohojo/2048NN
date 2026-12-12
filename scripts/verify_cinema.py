"""Account for all baseline and added tests, formatting findings and wheel bytes."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from scripts.cinema_guard import BASE, ROOT, RUN
from scripts.phase70_support import write_json
from scripts.phase613r_store import sha


def git(*args):
    return subprocess.check_output(["git", *args])


def tests():
    folder = RUN / "suite-final"
    local = folder / "temp"
    local.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", TMP=str(local.resolve()), TEMP=str(local.resolve()))
    collection = folder / "all.json"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-p",
        "scripts.check_phase621",
    ]
    if not collection.exists():
        subprocess.run(
            [*command, "--collect-only"],
            env=dict(env, PHASE621_COLLECTION_PATH=str(collection)),
            check=True,
        )
    collected = json.loads(collection.read_bytes())
    old = json.loads((ROOT / "baseline-nodeids.json").read_bytes())
    assert len(old) == len(set(old)) == 666
    assert set(old) <= set(collected) and len(collected) >= 666
    files = sorted({node.split("::")[0] for node in collected})
    timed = "tests/test_phase52.py"
    verified, records = [], {}
    for file in [timed, *(p for p in files if p != timed)]:
        stem = Path(file).stem
        attempts = []
        for attempt in range(3):
            xml = folder / f"{stem}-{attempt}.xml"
            nodeids = folder / f"{stem}-{attempt}.json"
            if xml.exists():
                saved = list(ET.parse(xml).getroot().iter("testsuite"))
                returncode = int(
                    any(
                        int(r.attrib.get(k, 0))
                        for r in saved
                        for k in ("skipped", "errors", "failures")
                    )
                )
            else:
                completed = subprocess.run(
                    [*command, file, f"--junitxml={xml}"],
                    env=dict(env, PHASE621_COLLECTION_PATH=str(nodeids)),
                )
                returncode = completed.returncode
            suite = list(ET.parse(xml).getroot().iter("testsuite"))
            totals = {
                key: sum(int(s.attrib.get(key, 0)) for s in suite)
                for key in ("tests", "skipped", "errors", "failures")
            }
            attempts.append({"returncode": returncode, **totals})
            if not any(attempts[-1][k] for k in ("returncode", "skipped", "errors", "failures")):
                break
        records[file] = attempts
        assert not any(attempts[-1][k] for k in ("returncode", "skipped", "errors", "failures")), (
            file
        )
        ids = json.loads(nodeids.read_bytes())
        assert len(ids) == attempts[-1]["tests"]
        verified += ids
    assert len(verified) == len(set(verified)) == len(collected)
    assert sorted(verified) == sorted(collected)
    write_json(
        ROOT / "tests-final.json",
        {
            "baseline": len(old),
            "tests": len(verified),
            "files": len(files),
            "new_nodeids": sorted(set(verified) - set(old)),
            "baseline_preserved": True,
            "collected_nodeids_exact_match": True,
            "omitted": 0,
            "duplicate": 0,
            "legacy_timed_attempts": records[timed],
            "suites": records,
            "source_sha256": {
                p.as_posix(): sha(p.read_bytes())
                for base in (Path("src/learning_2048/cinema"), Path("tests/test_cinema.py"))
                for p in ([base] if base.is_file() else base.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts
            },
        },
    )


def quality(tag=""):
    ruff = Path(sys.executable).with_name("ruff.exe")
    subprocess.run([ruff, "check", "."], check=True)
    changed = sorted(
        set(
            git("diff", "--name-only", BASE, "--", "*.py").decode().splitlines()
            + git("ls-files", "--others", "--exclude-standard", "--", "*.py").decode().splitlines()
        )
    )
    subprocess.run([ruff, "format", "--check", *changed], check=True)
    full = subprocess.run([ruff, "format", "--check", "."], capture_output=True, text=True)
    findings = [
        s.removeprefix("Would reformat: ")
        for s in full.stdout.splitlines()
        if s.startswith("Would reformat: ")
    ]
    assert len(findings) == 67 and full.returncode == 1
    for name in findings:
        path = Path(name)
        assert path.read_bytes().replace(b"\r\n", b"\n") == git("show", f"{BASE}:{path.as_posix()}")
    target = RUN / f"wheel{tag}"
    tmp = RUN / f"wheel-temp{tag}"
    tmp.mkdir()
    subprocess.run(
        [".tools/bootstrap/bin/uv.exe", "build", "--offline", "--wheel", "--out-dir", target],
        env=dict(os.environ, TMP=str(tmp.resolve()), TEMP=str(tmp.resolve())),
        check=True,
    )
    [wheel] = target.glob("*.whl")
    with ZipFile(wheel) as built:
        for path in Path("src/learning_2048/cinema").rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                assert built.read(path.relative_to("src").as_posix()) == path.read_bytes()
        for path in Path("src/learning_2048/afterstate").glob("*.py"):
            assert built.read(path.relative_to("src").as_posix()) == path.read_bytes()
        replay = "learning_2048/gen2/replay_static/study.js"
        assert built.read(replay) == (Path("src") / replay).read_bytes()
    write_json(
        ROOT / f"quality{tag}.json",
        {
            "lint": True,
            "changed_python": changed,
            "legacy_format_findings": len(findings),
            "new_format_findings": 0,
            "wheel": wheel.as_posix(),
            "wheel_sha256": sha(wheel.read_bytes()),
            "wheel_size": wheel.stat().st_size,
            "package_and_replay_bytes_verified": True,
            "source_sha256": {name: sha(Path(name).read_bytes()) for name in changed},
        },
    )


if __name__ == "__main__":
    {
        "tests": tests,
        "quality": quality,
        "closing-quality": lambda: quality("-final"),
        "reviewed-quality": lambda: quality("-reviewed"),
    }[sys.argv[1]]()
