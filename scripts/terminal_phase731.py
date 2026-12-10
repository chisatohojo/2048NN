"""Write the post-commit proof without changing tracked research records."""

import os
import subprocess
from pathlib import Path

import psutil

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase731_guard import ROOT, RUN, phase_seconds, research_seconds


def main():
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    live = []
    invocation = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.pid not in invocation and "python" in p.info["name"].lower():
                command = " ".join(p.info["cmdline"] or [])
                if "phase731" in command:
                    live.append({"pid": p.pid, "command": command})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    assert not live
    audit = read(ROOT / "completion-audit.json")
    assert (
        sha(Path("docs/phase731-report.md").read_bytes())
        == read(ROOT / "closure.json")["report_sha256"]
    )
    if audit["formal_training_games"]:
        from scripts.phase731_evaluate import verify

        verify()
    elapsed, research = phase_seconds(), research_seconds()
    size = sum(p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file())
    assert elapsed < 7200 and research < 1800 and size < 2 * 1024**3
    write_json(
        RUN / "terminal-proof.json",
        {
            "final_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "working_tree_clean": True,
            "live_phase_processes": live,
            "formal_training_games": audit["formal_training_games"],
            "formal_evaluation_games": audit["formal_evaluation_games"],
            "new_diagnostic_games": 0,
            "protected_files": audit["old_assets"]["unique_files"],
            "replays_verified": audit["replays_verified"],
            "phase_seconds": elapsed,
            "excluded_inactive_seconds": read(ROOT / "resume-accounting.json")[
                "excluded_inactive_seconds"
            ],
            "research_seconds": research,
            "artifact_bytes": size,
            "artifact_scope": "Before adding this proof",
            "peak_tree_rss_bytes": audit["max_rss_bytes"],
            "report_sha256": read(ROOT / "closure.json")["report_sha256"],
            "phase732_started": False,
            "push_performed": False,
        },
    )


if __name__ == "__main__":
    main()
