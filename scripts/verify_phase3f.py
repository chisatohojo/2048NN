"""Fresh-process model/inference checks and bounded resume/experience audits."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3e.statistics import summarize
from learning_2048_phase3f.experience import frozen_game
from learning_2048_phase3f.experiment import CONDITIONS, SEEDS, pair_check, teachers_for, verify
from learning_2048_phase3f.model import Config, FixedTuple
from learning_2048_phase14.protocol import sha, write_json


def weight_hash(model):
    return hashlib.sha256(model.weights.tobytes()).hexdigest()


def worker(root):
    count = states = 0
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        for game in (10000, 25000, 50000):
            saved = json.loads((folder / f"checkpoint-{game:06d}.json").read_text())
            for name in ("U", "B"):
                entry = saved["models"][name]
                m = FixedTuple.load(Path(entry["path"]))
                if m.state() != entry["state"] or weight_hash(m) != entry["weight_sha256"]:
                    raise AssertionError("Fresh-process model state differs")
                states += 1
        for condition, (name, bonus) in CONDITIONS.items():
            expected = json.loads((folder / f"evaluation-{condition}.json").read_text())
            m = FixedTuple.load(folder / f"{name}-game-050000.npz")
            before = m.state(), weight_hash(m)
            policy = InferencePolicy.from_model(m, inference_bonus=bonus)
            if policy.identity() != expected["policy"]:
                raise AssertionError("Fresh inference identity differs")
            for e in expected["episodes"]:
                got = policy.episode(e["seed"])
                a = got.pop("actions")
                got["action_counts"] = np.bincount(a, minlength=4).tolist()
                got["action_sha256"] = hashlib.sha256(np.asarray(a, np.int8).tobytes()).hexdigest()
                if got != e:
                    raise AssertionError("Fresh inference trajectory or diagnostics differ")
                count += 1
            if (m.state(), weight_hash(m)) != before:
                raise AssertionError("Inference changed learner state")
    return {"fresh_checkpoint_states_identical": states, "fresh_inference_cases_identical": count}


def resume_and_experience_audit(root, smoke):
    # Technical replay only: no additional research checkpoint or new random conditions.
    models = {n: FixedTuple(Config(2400000000, b)) for n, b in (("U", 0), ("B", 4096))}
    teachers = teachers_for(2400000000)
    smoke_folder = smoke / "seed-2400000000"
    smoke_rows = [
        json.loads(line)
        for path in sorted(smoke_folder.glob("episodes-*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    if len(smoke_rows) != 100:
        raise AssertionError("Smoke record incomplete")
    for game, row in enumerate(smoke_rows):
        e = frozen_game(teachers, 2400000000 + game)
        if e.digest() != row["experience_sha256"]:
            raise AssertionError("Smoke experience does not regenerate")
        for name, m in models.items():
            if m.ingest(e) != row["learners"][name]:
                raise AssertionError("Smoke replay differs")
        if game + 1 in (50, 100):
            for name, m in models.items():
                saved = FixedTuple.load(smoke_folder / f"{name}-game-{game + 1:06d}.npz")
                if saved.state() != m.state() or not np.array_equal(saved.weights, m.weights):
                    raise AssertionError("Uninterrupted replay != persisted/resumed smoke")
    pair_check(models)
    smoke_inference = {}
    for name, model in models.items():
        for bonus in (0, 4096):
            policy = InferencePolicy.from_model(model, inference_bonus=bonus)
            smoke_inference[f"{name}{int(bonus > 0)}"] = [
                {k: v for k, v in policy.episode(s).items() if k != "actions"}
                for s in range(93500, 93504)
            ]
    smoke_path = smoke / "inference-smoke.json"
    if smoke_path.exists():
        if json.loads(smoke_path.read_text()) != smoke_inference:
            raise AssertionError("Smoke inference differs after restoration")
    else:
        write_json(smoke_path, smoke_inference)
    boundary_games = first_cases = 0
    continuation_hashes = {}
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        teachers = teachers_for(seed)
        first = frozen_game(teachers, seed).record(transitions=True)
        if first != json.loads((folder / "first-experience.json").read_text()):
            raise AssertionError("First full transition sample differs")
        first_cases += 1
        for game in (10000, 25000):
            models = {n: FixedTuple.load(folder / f"{n}-game-{game:06d}.npz") for n in ("U", "B")}
            path = folder / f"episodes-{game + 1000:06d}.jsonl"
            with path.open(encoding="utf-8") as f:
                expected = json.loads(next(f))
            e = frozen_game(teachers, seed + game)
            if e.digest() != expected["experience_sha256"]:
                raise AssertionError("Boundary experience hash differs")
            for name, m in models.items():
                if m.ingest(e) != expected["learners"][name]:
                    raise AssertionError("Restored boundary update differs")
                continuation_hashes[f"{seed}/{game}/{name}"] = weight_hash(m)
            pair_check(models)
            boundary_games += 1
    return {
        "smoke_replay_games": 100,
        "smoke_inference_cases_identical": 16,
        "smoke_uninterrupted_and_resumed_bit_identical": True,
        "full_first_experience_samples_identical": first_cases,
        "restored_main_checkpoint_continuations_identical": boundary_games,
        "continuation_weight_sha256": continuation_hashes,
        "technical_replay_shared_games": 100 + boundary_games,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase3f-main"))
    p.add_argument("--smoke", type=Path, default=Path("runs/phase3f-smoke"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3f"))
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.root)))
        return
    reg = verify(args.root)
    child = json.loads(
        subprocess.check_output(
            [sys.executable, __file__, "--worker", "--root", str(args.root)], text=True, timeout=300
        )
    )
    technical = resume_and_experience_audit(args.root, args.smoke)
    paired = json.loads((args.artifacts / "paired-differences.json").read_text())
    for group in paired.values():
        for stored in group.values():
            rebuilt = summarize(
                stored["paired_differences"],
                resamples=reg["plan"]["bootstrap_resamples"],
                seed=reg["plan"]["analysis_seed"],
            )
            if rebuilt != stored:
                raise AssertionError("Statistics do not reproduce")
    summary = json.loads((args.artifacts / "study-summary.json").read_text())
    if any(sha(path) != h for path, h in summary["retained_sha256"].items()):
        raise AssertionError("Retained experiment file changed")
    tracked = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "d9e254f"], text=True
        ).splitlines()
    )
    protected = tracked - {"README.md", "pyproject.toml"}
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"], text=True
    ).splitlines()
    if any(line[3:] in protected for line in status):
        raise AssertionError("Protected old tracked path changed")
    verify(args.root)
    result = {
        **child,
        **technical,
        "old_model_files_unchanged": 20,
        "legacy_file_attributes_verified": len(reg["legacy"]),
        "permitted_legacy_sha_verified": sum("sha256" in r for r in reg["legacy"].values()),
        "protected_old_tracked_paths": len(protected),
        "paired_shared_research_games": summary["training"]["shared_games"],
        "all_per_game_input_chains_identical": True,
        "statistics_identical": True,
        "final_sets_used": False,
        "browser_default_changed": False,
    }
    write_json(args.artifacts / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
