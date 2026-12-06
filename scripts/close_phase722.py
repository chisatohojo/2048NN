"""Final frozen-artifact, budget and process closure for diagnostic-only work."""

import os
import subprocess
from pathlib import Path

import psutil

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase721_study import verify
from scripts.phase722_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    verify()
    audit = read(ROOT / "completion-audit.json")
    assert audit["new_training_games"] == audit["new_evaluation_games"] == 0
    assert read(ROOT / "experience.json")["training_games"] == 9000
    assert read(ROOT / "experience.json")["evaluation_games"] == 2800
    assert len(read(ROOT / "samples.json")["boards"]) == 256
    assert len(read(ROOT / "comparison.json")["models"]) == 17
    assert read(ROOT / "protection-before.json") == read(ROOT / "protection-after.json")
    assert sha(Path("docs/phase722-report.md").read_bytes()) == audit["report_sha256"]
    for name, checksum in read(ROOT / "quality-reviewed.json")["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == checksum
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in RUN.glob("research-*.started"))
    assert all(
        read(ROOT / f"{p.stem}-resources.json")["returncode"] == 0
        for p in RUN.glob("research-*.started")
    )
    excluded = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    live = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.pid not in excluded and "python" in (p.info["name"] or "").lower():
            if "phase722" in " ".join(p.info["cmdline"] or []):
                live.append(p.pid)
    assert not live, live
    assert not Path("runs/phase723").exists()
    assert not subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    ).strip()
    total = {
        "baseline": BASE,
        "new_training_games": 0,
        "new_evaluation_games": 0,
        "phase_complete": True,
        "all_research_intervals_sealed": True,
        "live_phase_processes": live,
        "tests": 666,
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": bytes_used(ROOT, RUN),
        "peak_rss_bytes": max(
            read(p)["peak_tree_rss_bytes"] for p in ROOT.glob("*-resources.json")
        ),
        "report_sha256": audit["report_sha256"],
        "push_performed": False,
        "phase723_started": False,
        "stop_after_phase": True,
    }
    assert total["research_seconds"] < 1800 and total["phase_seconds"] < 6900
    assert total["artifact_bytes"] < 2 * 1024**3 and total["peak_rss_bytes"] < 1024**3
    write_json(ROOT / "closure.json", total)


if __name__ == "__main__":
    main()
