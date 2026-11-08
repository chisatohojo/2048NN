"""Verify saved inference and restored state without more learning or old-seed reruns."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3a.model import load_extended
from learning_2048_phase3b.protocol import NEW_SEEDS, OLD_SEEDS, validate, verify
from learning_2048_phase3b.statistics import paired
from learning_2048_phase14.experiment import evaluate
from learning_2048_phase14.model import Config
from learning_2048_phase14.protocol import sha, write_json

FRESH_PROCESS = """
import json,sys
from dataclasses import asdict
from pathlib import Path
from learning_2048_phase3a.model import load_extended
from learning_2048_phase3a.experiment import weight_hash
root=Path(sys.argv[1])
result={}
for path in sorted(root.glob('seed-*/game-*.npz')):
    model=load_extended(path)
    result[path.as_posix()]={'weight_sha256':weight_hash(model),'games':model.games,
        'steps':model.steps,'updates':model.updates,'config':asdict(model.config),
        'next_game_seed':model.config.seed+model.games,
        'next_policy_seed':model.config.seed+model.games+2**40}
print(json.dumps(result))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3b"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3b"))
    args = parser.parse_args()
    plan_path = Path("configs/phase3b-plan.json")
    plan = validate(json.loads(plan_path.read_text()))
    verify(args.root, plan, plan_path)
    inventory = json.loads((args.root / "legacy-inventory.json").read_text())
    if any(sha(p) != h for p, h in inventory.items()):
        raise AssertionError("Legacy artifact changed")
    old_tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "26b6f5f"], text=True
    ).splitlines()
    protected = [p for p in old_tracked if p not in ("README.md", "pyproject.toml")]
    if subprocess.check_output(["git", "diff", "26b6f5f", "--", *protected], text=True):
        raise AssertionError("A protected old tracked file changed")
    child = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", FRESH_PROCESS, str(args.root)], text=True, timeout=120
        )
    )
    checked_states = checked_games = 0
    for path in sorted(args.root.glob("seed-*/game-*.npz")):
        model = load_extended(path)
        expected = {
            "weight_sha256": weight_hash(model),
            "games": model.games,
            "steps": model.steps,
            "updates": model.updates,
            "config": asdict(model.config),
            "next_game_seed": model.config.seed + model.games,
            "next_policy_seed": model.config.seed + model.games + 2**40,
        }
        if child[path.as_posix()] != expected:
            raise AssertionError("Fresh-process restored state differs")
        if model.config != Config(seed=model.config.seed):
            raise AssertionError("Hyperparameters changed")
        checked_states += 1
        if model.games in (50000, 100000):
            record = json.loads(
                path.with_name(path.name.replace("game-", "checkpoint-"))
                .with_suffix(".json")
                .read_text()
            )
            before = (model.games, model.steps, model.updates, weight_hash(model))
            actual = evaluate(model, [e["seed"] for e in record["episodes"]])
            if actual != record["episodes"] or before != (
                model.games,
                model.steps,
                model.updates,
                weight_hash(model),
            ):
                raise AssertionError("Saved-model inference/state mismatch")
            checked_games += len(actual)
    rows = []
    for seed in OLD_SEEDS + NEW_SEEDS:
        folder = (Path(plan["old_root"]) if seed in OLD_SEEDS else args.root) / f"seed-{seed}"
        before = json.loads((folder / "checkpoint-050000.json").read_text())["episodes"]
        after = json.loads((folder / "checkpoint-100000.json").read_text())["episodes"]
        rows.append([int(b["won"]) - int(a["won"]) for a, b in zip(before, after, strict=True)])
    differences = np.asarray(rows, dtype=float)
    actual = paired(
        differences,
        np.zeros_like(differences),
        resamples=plan["bootstrap_resamples"],
        seed=plan["analysis_seed"],
    )
    actual.pop("paired_differences")
    summary = json.loads((args.artifacts / "study-summary.json").read_text())
    if actual != summary["primary"]:
        raise AssertionError("Ten-seed statistical results do not reproduce")
    if summary["resources"]["learning_games"] != 500000:
        raise AssertionError("Budget accounting mismatch")
    result = {
        "legacy_files_sha256_verified": len(inventory),
        "protected_tracked_files": len(protected),
        "old_seed_learning_or_evaluation_reruns": 0,
        "new_checkpoint_inference_games_identical": checked_games,
        "fresh_process_checkpoint_states_identical": checked_states,
        "primary_statistics_identical": True,
        "recorded_learning_executions": 500000,
        "verification_learning_executions": 0,
        "final_sets_used": False,
    }
    write_json(args.artifacts / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
