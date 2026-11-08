"""Verify protected sources, fresh-process restoration and saved inference; no learning."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3c.model import TraceTuple
from learning_2048_phase3c.protocol import validate, verify
from learning_2048_phase3c.statistics import contrast
from learning_2048_phase14.experiment import evaluate
from learning_2048_phase14.protocol import sha, write_json

CHILD = """
import json,sys
from pathlib import Path
from dataclasses import asdict
from learning_2048_phase3c.model import TraceTuple
from learning_2048_phase3a.experiment import weight_hash
out={}
for path in sorted(Path(sys.argv[1]).rglob('*.npz')):
    m=TraceTuple.load(path)
    out[path.as_posix()]={'weights':weight_hash(m),'config':asdict(m.config),
        'counters':[m.games,m.steps,m.updates,m.feature_writes],
        'next_game_seed':m.config.seed+m.games,
        'next_policy_seed':m.config.seed+m.games+2**40}
print(json.dumps(out))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3c"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3c"))
    args = parser.parse_args()
    plan = validate(json.loads(Path("configs/phase3c-plan.json").read_text()))
    registration = verify(args.root, plan)
    old_files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "9a5ff00"], text=True
    ).splitlines()
    protected = [p for p in old_files if p not in ("README.md", "pyproject.toml")]
    if subprocess.check_output(["git", "diff", "9a5ff00", "--", *protected], text=True):
        raise AssertionError("Protected old tracked files changed")
    child = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", CHILD, str(args.root)], text=True, timeout=120
        )
    )
    states = games = 0
    for path in sorted(args.root.rglob("*.npz")):
        model = TraceTuple.load(path)
        expected = {
            "weights": weight_hash(model),
            "config": asdict(model.config),
            "counters": [model.games, model.steps, model.updates, model.feature_writes],
            "next_game_seed": model.config.seed + model.games,
            "next_policy_seed": model.config.seed + model.games + 2**40,
        }
        if child[path.as_posix()] != expected:
            raise AssertionError("Fresh-process state differs")
        states += 1
        if path.name.startswith("game-"):
            record = json.loads(
                path.with_name(path.name.replace("game-", "checkpoint-"))
                .with_suffix(".json")
                .read_text()
            )
            actual = evaluate(model, [e["seed"] for e in record["episodes"]])
            if actual != record["episodes"] or weight_hash(model) != expected["weights"]:
                raise AssertionError("Saved inference differs or changed weights")
            if [model.games, model.steps, model.updates, model.feature_writes] != expected[
                "counters"
            ]:
                raise AssertionError("Inference changed counters")
            games += len(actual)
    summary = json.loads((args.artifacts / "study-summary.json").read_text())
    if any(sha(p) != h for p, h in summary["retained_sha256"].items()):
        raise AssertionError("Retained experiment artifact changed")
    paired = json.loads((args.artifacts / "paired-differences.json").read_text())
    for lam, group in paired.items():
        for metric, stored in group.items():
            differences = np.asarray(stored["paired_differences"])
            rebuilt = contrast(
                differences,
                np.zeros_like(differences),
                resamples=plan["bootstrap_resamples"],
                seed=plan["analysis_seed"],
            )
            if stored != rebuilt:
                raise AssertionError(f"Statistics differ: {lam}/{metric}")
    result = {
        "legacy_sha256_verified": len(registration["legacy_sha256"]),
        "protected_tracked_files": len(protected),
        "fresh_process_states_identical": states,
        "new_checkpoint_validation_games_identical": games,
        "old_model_learning_or_evaluation_reruns": 0,
        "verification_learning_games": 0,
        "main_learning_games": sum(r["learning_games"] for r in summary["resources"].values()),
        "paired_statistics_identical": True,
        "final_sets_used": False,
    }
    write_json(args.artifacts / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
