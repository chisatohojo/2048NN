"""Verify frozen evidence and paired-game results without replay."""

import hashlib
import json
import subprocess
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = json.loads(Path("configs/phase611-plan.json").read_text())
    original_models = json.loads(Path("configs/phase65-preregistration.json").read_text())["models"]
    if plan["teachers"] != original_models:
        raise ValueError("Evaluation models differ from Phase 6.5")
    source_audit = json.loads(Path("artifacts/phase611/source-audit.json").read_text())
    if not source_audit["all_sources_matched_immediately_after_evaluation"]:
        raise ValueError("Evaluation source audit failed")
    post_changes = {"scripts/verify_phase68.py", "tests/test_phase68_compatibility.py"}
    for path, expected in plan["source_sha256"].items():
        entry = source_audit["source_hashes"][path]
        if entry["registered"] != expected or entry["post_evaluation"] != expected:
            raise ValueError("Evaluation source audit differs")
        if path in post_changes:
            blob = subprocess.check_output(
                ["git", "show", f"{source_audit['execution_commit']}:{path}"]
            )
            if hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError("Frozen pre-hardening source differs")
        elif sha(path) != expected:
            raise ValueError(f"Registered source changed: {path}")
    for record in plan["teachers"].values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Teacher changed")
    calibration = json.loads(Path("artifacts/phase611/calibration.json").read_text())
    if (
        calibration["threshold"] != plan["threshold"]
        or calibration["node_budget"] != plan["budget"]
        or len(calibration["games"]) != 20
    ):
        raise ValueError("Calibration differs")
    for record in calibration["games"]:
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Calibration trace changed")
    gate = json.loads(Path("artifacts/phase611/gate.json").read_text())
    if gate["positions"] != 10000 or gate["max_abs_error"] != 0 or gate["action_mismatches"]:
        raise ValueError("Two-ply gate failed")
    root = Path("runs/phase611-main")
    journal = root / "evaluation.jsonl"
    if sha(journal) != source_audit["evaluation_sha256"]:
        raise ValueError("Evaluation log changed")
    rows = [json.loads(x) for x in journal.read_text().splitlines()]
    events = {r["id"]: r for r in rows}
    if len(events) != 3000 or len(rows) != len(events):
        raise ValueError("Missing or duplicate game")
    for i in range(5):
        for j in range(200):
            for c in "ABC":
                r = events[f"{i}/{j}/{c}"]
                if (
                    r["model"] != i
                    or r["seed"] != plan["evaluation_seed_start"] + j
                    or r["condition"] != c
                    or r["over"] == r["truncated"]
                    or r["reached"]
                    or not 0 < r["steps"] <= 4000
                    or r["aborts"] > r["triggers"]
                    or (c == "C" and r["max_nodes"] > plan["budget"])
                ):
                    raise ValueError("Invalid evaluation event")
            a, b = events[f"{i}/{j}/A"], events[f"{i}/{j}/B"]
            if any(
                a[k] != b[k]
                for k in (
                    "action_sha256",
                    "score",
                    "max_tile",
                    "steps",
                    "nodes",
                    "over",
                    "truncated",
                )
            ):
                raise ValueError("Two-ply paired games differ")
    if (root / "active.lock").exists():
        raise ValueError("Active lock remains")
    result = {
        "evaluation_source_hashes_matched_before_poststudy_verifier_hardening": len(
            plan["source_sha256"]
        ),
        "poststudy_changes": sorted(post_changes),
        "teachers_verified": len(plan["teachers"]),
        "calibration_games_verified": len(calibration["games"]),
        "two_ply_gate_positions": gate["positions"],
        "two_ply_gate_max_abs_error": gate["max_abs_error"],
        "paired_game_action_hashes_equal": 1000,
        "evaluation_games": len(rows),
        "evaluation_sha256": sha(journal),
        "selective_triggers": sum(r["triggers"] for r in rows),
        "selective_fallbacks": sum(r["aborts"] for r in rows),
        "elapsed_seconds_including_60s_preflight": max(r["elapsed"] for r in rows),
        "peak_sampled_rss_bytes": max(r["rss"] for r in rows),
        "run_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
    }
    target = Path("artifacts/phase611/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Previous verification differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
