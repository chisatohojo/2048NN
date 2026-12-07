"""Seal the HOLD outcome, source checks and absence of formal experiment processes."""

import os
import subprocess
from pathlib import Path

import psutil

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    audit = read(ROOT / "completion-audit.json")
    assert audit["status"] == "HOLD" and not read(ROOT / "budget-gate.json")["passed"]
    assert not (RUN / "formal").exists()
    assert read(ROOT / "protection-before.json") == read(ROOT / "protection-after.json")
    assert read(ROOT / "view-audit.json")["new_games"] == 0
    assert read(ROOT / "technical-results.json")["replays_verified"] == 124
    for c in "ABCD":
        assert len(list(Store(RUN / "technical" / f"{c}-0" / "games").iter_records())) == 31
    assert sha(Path("docs/phase723-report.md").read_bytes()) == audit["report_sha256"]
    for name, digest in read(ROOT / "quality.json")["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == digest
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in RUN.glob("research-*.started"))
    excluded = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    live = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.pid not in excluded and "python" in (p.info["name"] or "").lower():
            if "phase723" in " ".join(p.info["cmdline"] or []):
                live.append(p.pid)
    assert not live, live
    assert not Path("runs/phase724").exists()
    assert not subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    ).strip()
    total = {
        "baseline": BASE,
        "status": "HOLD",
        "phase_complete": True,
        "formal_training_games": 0,
        "formal_evaluation_games": 0,
        "formal_models_completed": 0,
        "sealed_technical_games": 124,
        "discarded_unsealed_attempts": 1,
        "technical_replays_verified": 124,
        "all_research_intervals_sealed": True,
        "live_phase_processes": live,
        "tests": 666,
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": bytes_used(ROOT, RUN),
        "max_rss_bytes": max(read(p)["peak_tree_rss_bytes"] for p in ROOT.glob("*-resources.json")),
        "report_sha256": audit["report_sha256"],
        "push_performed": False,
        "phase724_started": False,
        "stop_after_phase": True,
    }
    assert total["research_seconds"] < 1800 and total["phase_seconds"] < 6900
    assert total["artifact_bytes"] < 2 * 1024**3 and total["max_rss_bytes"] < 1024**3
    write_json(ROOT / "closure.json", total)


if __name__ == "__main__":
    main()
