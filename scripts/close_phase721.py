"""Close sealed evaluation intervals, validate archives and account final costs."""

import os
import subprocess
from pathlib import Path

import psutil

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase721_guard import BASE, ROOT, RUN, phase_seconds, research_seconds
from scripts.phase721_study import EVALUATION, HANDOFF, verify


def main():
    handoff = verify()
    result = read(ROOT / "results.json")
    assert {p.name for p in EVALUATION.iterdir() if p.is_dir()} == set(result["conditions"])
    for checkpoint in handoff["final_checkpoints"].values():
        ref = checkpoint["ref"]
        assert sha((Path(checkpoint["root"]) / ref["data"]).read_bytes()) == ref["sha256"]
    audit = read(ROOT / "completion-audit.json")
    assert read(ROOT / "budget-gate.json")["passed"]
    assert audit["report_sha256"] == sha(Path("docs/phase721-report.md").read_bytes())
    assert read(ROOT / "protection-before.json") == read(ROOT / "protection-after.json")
    assert read(ROOT / "phase720-before.json") == read(ROOT / "phase720-after.json")
    checksum = sha(HANDOFF.read_bytes())
    census = {}
    for name, summary in result["conditions"].items():
        records = list(Store(EVALUATION / name).iter_records())
        assert len(records) == 200
        assert [ref["index"] for ref, _ in records] == list(range(200))
        assert [row["game"]["seed"] for _, row in records] == handoff["evaluation_seeds"]
        assert all(
            row["model_sha256"] == summary["model_sha256"]
            and row["handoff_sha256"] == checksum
            and ref["sequence"] == 0
            for ref, row in records
        )
        census[name] = len(records)
    assert len(census) == 14 and sum(census.values()) == result["replays_verified"] == 2800
    markers = sorted(RUN.glob("research-*.started"))
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in markers)
    assert all(read(ROOT / f"{p.stem}-resources.json")["returncode"] == 0 for p in markers)
    excluded = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    live = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if process.pid in excluded or "python" not in (process.info["name"] or "").lower():
            continue
        command = " ".join(process.info["cmdline"] or [])
        if "721" in command:
            live.append({"pid": process.pid, "command": command})
    assert not live, live
    assert not Path("runs/phase722").exists()
    assert not subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    ).strip()
    assert read(ROOT / "view-late-audit.json")["tile_text_fits"]
    quality = read(ROOT / "quality-reviewed.json")
    for name, digest in quality["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == digest
    total = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": bytes_used(ROOT, RUN),
        "max_tree_rss_bytes": max(
            read(p)["peak_tree_rss_bytes"] for p in ROOT.glob("*-resources.json")
        ),
    }
    assert total["research_seconds"] < 1800 and total["phase_seconds"] < 6900
    assert total["artifact_bytes"] < 2 * 1024**3 and total["max_tree_rss_bytes"] < 1024**3
    prior = read("artifacts/phase720/closure.json")
    write_json(
        ROOT / "closure.json",
        {
            "baseline": BASE,
            "phase_complete": True,
            "formal_evaluation_games": 2800,
            "formal_training_games": 0,
            "replays_verified": 2800,
            "preserved_complete_final_checkpoints": 3,
            "preserved_milestone_models": 12,
            "evaluation_census": census,
            "protected_files": audit["protected_files"],
            "all_research_intervals_sealed": True,
            "live_phase_processes": live,
            "tests": 666,
            "report_sha256": audit["report_sha256"],
            "handoff_sha256": checksum,
            **total,
            "combined_research_seconds": prior["research_seconds"] + total["research_seconds"],
            "combined_phase_seconds": prior["phase_seconds"] + total["phase_seconds"],
            "combined_artifact_bytes": prior["artifact_bytes"] + total["artifact_bytes"],
            "push_performed": False,
            "phase722_started": False,
            "stop_after_phase": True,
        },
    )


if __name__ == "__main__":
    main()
