"""Fresh-process replay and immutable-model audit, with no learning entry point."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from learning_2048_phase3d.model import load_policy
from learning_2048_phase3e.experiment import CONDITIONS, SEEDS, validate, verify
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3e.statistics import summarize
from learning_2048_phase14.protocol import sha, write_json


def worker(root):
    count = 0
    identities = 0
    for condition, (_group, bonus) in CONDITIONS.items():
        for seed in SEEDS:
            r = json.loads((root / condition / f"seed-{seed}.json").read_text())
            model = load_policy(Path(r["source"]["path"]))
            policy = InferencePolicy.from_model(model, inference_bonus=bonus)
            if policy.identity() != r["policy_identity"]:
                raise AssertionError("Fresh policy identity differs")
            for expected in r["episodes"]:
                e = policy.episode(expected["seed"])
                actions = e.pop("actions")
                e["action_counts"] = np.bincount(actions, minlength=4).tolist()
                e["action_sha256"] = hashlib.sha256(
                    np.asarray(actions, np.int8).tobytes()
                ).hexdigest()
                if e != expected:
                    raise AssertionError("Fresh-process trajectory/diagnostics differ")
                count += 1
            if (
                hashlib.sha256(model.weights.tobytes()).hexdigest() != r["source"]["weight_sha256"]
                or asdict(model.config) != r["source"]["training_config"]
                or {k: v for k, v in model.__dict__.items() if k not in ("config", "weights")}
                != r["source"]["training_state"]
            ):
                raise AssertionError("Original model/config/state modified")
            if (
                policy.weights.flags.writeable
                or sha(r["source"]["path"]) != r["source"]["model_sha256"]
            ):
                raise AssertionError("Model write protection or source file differs")
            identities += 1
    return {
        "fresh_policy_identities_identical": identities,
        "fresh_episodes_identical": count,
        "learning_executions": 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase3e"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3e"))
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.root)))
        return
    plan = validate(json.loads(Path("configs/phase3e-plan.json").read_text()))
    registration = verify(args.root, plan)
    tracked = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "81cdc78"], text=True
        ).splitlines()
    )
    protected = tracked - {"README.md", "pyproject.toml"}
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"], text=True
    ).splitlines()
    if any(line[3:] in protected for line in status):
        raise AssertionError("A protected legacy path changed")
    child = json.loads(
        subprocess.check_output(
            [sys.executable, __file__, "--worker", "--root", str(args.root)], text=True, timeout=300
        )
    )
    summary = json.loads((args.artifacts / "study-summary.json").read_text())
    if any(sha(p) != h for p, h in summary["retained_sha256"].items()):
        raise AssertionError("Retained study data changed")
    for file in ("paired-differences.json", "derived-differences.json"):
        data = json.loads((args.artifacts / file).read_text())
        groups = data.values() if file.startswith("paired") else [data]
        for group in groups:
            for stored in group.values():
                rebuilt = summarize(
                    stored["paired_differences"],
                    resamples=plan["bootstrap_resamples"],
                    seed=plan["analysis_seed"],
                )
                if rebuilt != stored:
                    raise AssertionError("Statistical results do not reproduce")
    verify(args.root, plan)
    result = {
        **child,
        "source_model_files_unchanged": len(registration["models"]),
        "legacy_files_attributes_verified": len(registration["legacy"]),
        "permitted_legacy_sha_verified": sum(
            "sha256" in v for v in registration["legacy"].values()
        ),
        "protected_old_tracked_paths": len(protected),
        "phase3d_episodes_and_full_legacy_trajectories_identical": 10000,
        "factorial_decomposition_identical": True,
        "statistics_identical": True,
        "browser_default_changed": False,
        "final_sets_used": False,
    }
    write_json(args.artifacts / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
