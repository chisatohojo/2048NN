"""Saved-state and inference checks without learning or final-set access."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3d.experiment import evaluate
from learning_2048_phase3d.model import BonusTuple, load_policy
from learning_2048_phase3d.protocol import validate, verify
from learning_2048_phase3d.statistics import contrast
from learning_2048_phase14.protocol import sha, write_json

CHILD = """
import json,sys
from pathlib import Path
from dataclasses import asdict
from learning_2048_phase3d.model import BonusTuple
from learning_2048_phase3a.experiment import weight_hash
out={}
for p in sorted(Path(sys.argv[1]).rglob('*.npz')):
 m=BonusTuple.load(p)
 out[p.as_posix()]={'config':asdict(m.config),'weights':weight_hash(m),
  'state':{k:v for k,v in m.__dict__.items() if k not in ('config','weights')},
  'next_seed':m.config.seed+m.games,'next_policy_seed':m.config.seed+m.games+2**40}
print(json.dumps(out))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase3d-main"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3d"))
    args = p.parse_args()
    plan = validate(json.loads(Path("configs/phase3d-plan.json").read_text()))
    registration = verify(args.root, plan)
    tracked = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "5c8f162"], text=True
        ).splitlines()
    )
    # Status checks working-tree/index integrity, without explicitly opening legacy final files.
    changed = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"], text=True
    ).splitlines()
    protected = tracked - {"README.md", "pyproject.toml"}
    if any(line[3:] in protected for line in changed):
        raise AssertionError("A protected old tracked path changed")
    child = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", CHILD, str(args.root)], text=True, timeout=120
        )
    )
    states = bgames = agames = 0
    for path in sorted(args.root.rglob("*.npz")):
        model = BonusTuple.load(path)
        expected = {
            "config": asdict(model.config),
            "weights": weight_hash(model),
            "state": {k: v for k, v in model.__dict__.items() if k not in ("config", "weights")},
            "next_seed": model.config.seed + model.games,
            "next_policy_seed": model.config.seed + model.games + 2**40,
        }
        if child[path.as_posix()] != expected:
            raise AssertionError("Fresh process state differs")
        states += 1
        if path.name.startswith("game-"):
            record = json.loads(
                path.with_name(path.name.replace("game-", "checkpoint-"))
                .with_suffix(".json")
                .read_text()
            )
            actual = evaluate(
                model, [e["seed"] for e in record["episodes"]], bonus=model.config.bonus
            )
            if actual != record["episodes"] or expected["weights"] != weight_hash(model):
                raise AssertionError("Saved B inference differs")
            if {
                k: v for k, v in model.__dict__.items() if k not in ("config", "weights")
            } != expected["state"]:
                raise AssertionError("Inference changed reward ledger/progress")
            bgames += len(actual)
    for path in sorted((args.root / "A").glob("*.json")):
        r = json.loads(path.read_text())
        model = load_policy(Path(r["model"]))
        actual = evaluate(model, [e["seed"] for e in r["episodes"]], bonus=0)
        if actual != r["episodes"]:
            raise AssertionError("Legacy A inference differs")
        agames += len(actual)
    summary = json.loads((args.artifacts / "study-summary.json").read_text())
    if any(sha(p) != h for p, h in summary["retained_sha256"].items()):
        raise AssertionError("Retained experiment file changed")
    paired = json.loads((args.artifacts / "paired-differences.json").read_text())
    for stored in paired.values():
        d = np.asarray(stored["paired_differences"])
        if (
            contrast(
                d,
                np.zeros_like(d),
                resamples=plan["bootstrap_resamples"],
                seed=plan["analysis_seed"],
            )
            != stored
        ):
            raise AssertionError("Paired statistics do not reproduce")
    result = {
        "legacy_files_attributes_verified": len(registration["legacy"]),
        "permitted_content_sha_verified": sum(
            "sha256" in v for v in registration["legacy"].values()
        ),
        "protected_old_tracked_paths": len(protected),
        "fresh_process_states_identical": states,
        "B_checkpoint_inference_games_identical": bgames,
        "A_inference_games_identical": agames,
        "verification_learning_games": 0,
        "main_learning_games": summary["resources"]["games"],
        "statistics_identical": True,
        "final_dataset_content_reads": 0,
        "final_sets_used": False,
    }
    write_json(args.artifacts / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
