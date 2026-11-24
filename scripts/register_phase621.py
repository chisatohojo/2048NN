"""Freeze the single fixed intervention, sources, models, seeds, and analysis before evaluation."""

import json
import subprocess
from pathlib import Path

from scripts.gate_phase621 import source_models
from scripts.phase621_support import (
    BASE,
    BOOTSTRAP_SEED,
    EVAL_START,
    GATE_SEED,
    ROOT,
    TECH_START,
    digest,
    write_json,
)


def main():
    gate = json.loads((ROOT / "gate.json").read_text())
    protected = json.loads((ROOT / "historical-before.json").read_text())
    technical = json.loads((ROOT / "technical-verification.json").read_text())
    if gate["status"] != "PASS" or protected["original_111154_verified"] != 111154:
        raise ValueError("Correctness/protection gate incomplete")
    if technical["games"] != 5:
        raise ValueError("Technical resume audit incomplete")
    baseline = json.loads((ROOT / "baseline-tests.json").read_text())
    if baseline["tests"] != 559 or not baseline["collected_nodeids_exact_match"]:
        raise ValueError("Baseline collection mismatch")
    prior = json.loads(Path("configs/phase618-plan.json").read_text())
    paths = set(prior["source_sha256"])
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE], text=True
    ).splitlines()
    paths.update(p for p in tracked if p.endswith((".py", ".toml")) or p == "uv.lock")
    paths.update(p.as_posix() for p in Path("scripts").glob("*phase621*.py"))
    paths.update(
        [
            "tests/test_phase621.py",
            "docs/phase621-preregistration.md",
            "artifacts/phase621/gate.json",
            "artifacts/phase621/technical-verification.json",
            "artifacts/phase621/historical-before.json",
            "scripts/check_phase621.py",
            "scripts/analyze_phase68_portable.py",
        ]
    )
    models = source_models()
    for model in models:
        if digest(Path(model["path"])) != model["sha256"]:
            raise ValueError("Model hash mismatch")
    write_json(
        ROOT / "seed-manifest.json",
        {
            "evaluation_common_seeds": list(range(EVAL_START, EVAL_START + 400)),
            "models_per_seed": list(range(5)),
            "normal_start_games": 2000,
            "technical_game_seeds": [TECH_START + i * 10 + j for i in range(5) for j in range(4)],
            "technical_runner_seed": TECH_START + 500,
            "synthetic_seed": GATE_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "historical_collision_count": protected["collisions"],
            "historical_manifest_sha256": protected["manifest_sha256"],
        },
    )
    paths.add("artifacts/phase621/seed-manifest.json")
    plan = {
        "baseline": BASE,
        "models": models,
        "source_sha256": {p: digest(Path(p)) for p in sorted(paths)},
        "seed_start": EVAL_START,
        "seed_count": 400,
        "models_count": 5,
        "max_moves": 12000,
        "coefficient": 100,
        "empty_cap": 4,
        "max_correction": 400,
        "where": "nonterminal second-ply afterstate leaf only; actual root >=4096",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": 5000,
        "technical_seeds": {
            "synthetic": GATE_SEED,
            "normal_start": [TECH_START + i * 10 + j for i in range(5) for j in range(4)],
            "runner_smoke": TECH_START + 500,
        },
        "primary": "paired conditional8192 rate B-A",
        "statistics": "five-model t95 df4 on unweighted model rate differences; separate "
        "5000 shared-seed cluster bootstrap95 on pooled arrival-weighted difference",
        "limits": {
            "rss_bytes": 1024**3,
            "artifact_bytes": 1900000000,
            "numeric_threads": 1,
            "cpu_affinity_count": 2,
            "phase_deadline_seconds": 6900,
            "stop_new_segments_seconds": 6800,
        },
        "checkpoint": "exclusive fsynced SHA-checked data+commit; 1000-move chunks; "
        "resume only committed unfinished game; orphan/lock/progress failure halts",
        "selection": "Exploratory fixed design; no coefficient/depth/model/default changes",
    }
    write_json(Path("configs/phase621-plan.json"), plan)
    print("Preregistration plan created; commit it and require clean worktree")


if __name__ == "__main__":
    main()
