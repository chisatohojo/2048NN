"""Check Phase 7.0 deliverables, links, frozen-source scope and verification evidence."""

import json
import re
import subprocess
from pathlib import Path

from scripts.phase70_support import BASE, ROOT, RUN, budget, write_json
from scripts.phase620_guard import digest

DOCS = [
    Path("docs/phase6-final-summary.md"),
    Path("docs/phase7-research-survey.md"),
    Path("docs/phase7-architecture.md"),
    Path("docs/phase7-evolution-arena-design.md"),
    Path("docs/phase7-roadmap.md"),
]
SCRIPTS = [
    Path("scripts/phase70_support.py"),
    Path("scripts/catalog_phase70_seeds.py"),
    Path("scripts/probe_phase70_browser.py"),
    Path("scripts/freeze_phase70.py"),
    Path("scripts/audit_phase70.py"),
]


def main():
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != BASE:
        raise ValueError("Audit must precede the final local commit")
    changed = subprocess.check_output(["git", "diff", "--name-only", BASE], text=True).splitlines()
    historical = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", BASE], text=True
        ).splitlines()
    )
    if historical.intersection(changed):
        raise ValueError("A historical tracked file was changed")
    after = json.loads((ROOT / "historical-after.json").read_text())
    if not after["all_unchanged"] or after["files_verified"] != 130902:
        raise ValueError("Historical hash verification missing")
    before = json.loads((ROOT / "historical-before.json").read_text())
    manifest_sha = digest(RUN / "historical-before.jsonl")
    if manifest_sha != before["manifest_sha256"] or manifest_sha != after["manifest_sha256"]:
        raise ValueError("Historical manifest or verification reference changed")
    index = json.loads((ROOT / "freeze-index.json").read_text())
    for section in (
        "control_models",
        "source_and_entrypoints",
        "original_reports",
        "original_config_and_seed_plans",
    ):
        for entry in index[section]:
            if digest(Path(entry["path"])) != entry["sha256"]:
                raise ValueError(f"Frozen index entry changed: {entry['path']}")
    ledger_path = Path(index["seed_ledger"]["path"])
    if digest(ledger_path) != index["seed_ledger"]["sha256"]:
        raise ValueError("Seed ledger changed after freeze index")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if len(ledger["entries"]) != 6637 or ledger["counts"]["metadata_failures"]:
        raise ValueError("Seed ledger incomplete")
    for entry in ledger["entries"]:
        intervals = entry["exact_recorded_intervals_inclusive"]
        if any(start > end for start, end in intervals):
            raise ValueError("Reversed seed interval")
        if any(intervals[n][1] >= intervals[n + 1][0] for n in range(len(intervals) - 1)):
            raise ValueError("Overlapping/unsorted seed intervals")
        if sum(end - start + 1 for start, end in intervals) != entry["unique_values"]:
            raise ValueError("Seed interval count mismatch")
    tests = json.loads((ROOT / "full-tests.json").read_text())
    if (
        tests["tests"] != 573
        or not tests["collected_nodeids_exact_match"]
        or any(
            tests[key]
            for key in ("failures", "errors", "skipped", "duplicate_nodeids", "omitted_nodeids")
        )
    ):
        raise ValueError("Incomplete test accounting")
    links = 0
    for doc in DOCS:
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            resolved = (doc.parent / target.split("#")[0]).resolve()
            if resolved == (ROOT / "completion-audit.json").resolve():
                continue
            if not resolved.exists():
                raise ValueError(f"Broken local link: {doc}: {target}")
            links += 1
    resources = {}
    for path in sorted(ROOT.glob("*-resources.json")):
        item = json.loads(path.read_text())
        if item["returncode"] or item["stop_reason"] or item["peak_tree_rss_bytes"] > 1024**3:
            raise ValueError(f"Failed verification job: {path}")
        if len(item["cpu_affinity"]) > 2 or item["numeric_threads"] != 1:
            raise ValueError("Resource limits changed")
        resources[path.name] = item
    for name in ("pytest", "ruff", "wheel", "preservation-final"):
        if name + "-resources.json" not in resources:
            raise ValueError(f"Required job missing: {name}")
    wheels = list((RUN / "final-wheel").glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Wheel missing/ambiguous")
    own_files = (
        DOCS
        + SCRIPTS
        + [path for root in (ROOT, RUN) for path in root.rglob("*") if path.is_file()]
    )
    size = sum(p.stat().st_size for p in own_files)
    if size > 1900000000:
        raise ValueError("New artifact quota exceeded")
    # The report links to this output. All other local links have been checked above.
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "elapsed_seconds_at_audit": budget(),
            "own_files_before_this_report": len(own_files),
            "own_bytes_before_this_report": size,
            "required_documents": [{"path": p.as_posix(), "sha256": digest(p)} for p in DOCS],
            "own_scripts": [{"path": p.as_posix(), "sha256": digest(p)} for p in SCRIPTS],
            "local_links_verified_excluding_self_report": links,
            "historical_tracked_files_modified": 0,
            "historical_files_unchanged": after["files_verified"],
            "historical_final_hash_result_reused": True,
            "freeze_index_entries_and_seed_ledger_rechecked": True,
            "seed_entries_validated": len(ledger["entries"]),
            "new_pytest_tests": 0,
            "wheel": {"path": wheels[0].as_posix(), "sha256": digest(wheels[0])},
            "job_resources": resources,
            "new_experimental_training_games": 0,
            "new_performance_evaluation_games": 0,
            "new_dependencies": 0,
            "scope": "Freeze, survey and design. Existing pytest technical fixtures ran. "
            "Resource peaks are sampled per verification job, not a system-wide hard cap.",
            "network": "Public research GET only; no local models/logs/code uploaded; no push.",
        },
    )


if __name__ == "__main__":
    main()
