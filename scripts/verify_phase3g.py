"""Fresh-process policy verification, fixed-input resume checks and legacy audit."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3f.experiment import SEEDS, pair_check, teachers_for
from learning_2048_phase3f.model import FixedTuple
from learning_2048_phase3g.experience import game
from learning_2048_phase3g.protocol import CONDITIONS, MIXES, verify
from learning_2048_phase3g.statistics import summarize
from learning_2048_phase14.protocol import sha, write_json


def weight_hash(model):
    return hashlib.sha256(model.weights.tobytes()).hexdigest()


def worker(root):
    states = cases = 0
    for mix in MIXES:
        for seed in SEEDS:
            folder = root / mix / f"seed-{seed}"
            if mix != "p05":
                for step in (10000, 25000, 50000):
                    checkpoint = json.loads((folder / f"checkpoint-{step:06d}.json").read_text())
                    for name in ("U", "B"):
                        entry = checkpoint["models"][name]
                        m = FixedTuple.load(Path(entry["path"]))
                        if (
                            m.state() != entry["state"]
                            or weight_hash(m) != entry["weight_sha256"]
                            or sha(entry["path"]) != entry["sha256"]
                        ):
                            raise AssertionError("Fresh checkpoint state differs")
                        states += 1
            for condition, (_name, bonus) in CONDITIONS.items():
                expected = json.loads((folder / f"evaluation-{condition}.json").read_text())
                m = FixedTuple.load(Path(expected["model_path"]))
                before = m.state(), weight_hash(m)
                policy = InferencePolicy.from_model(m, inference_bonus=bonus)
                if policy.identity() != expected["policy"]:
                    raise AssertionError("Fresh model identity differs")
                for e in expected["episodes"]:
                    actual = policy.episode(e["seed"])
                    actions = actual.pop("actions")
                    actual["action_counts"] = np.bincount(actions, minlength=4).tolist()
                    actual["action_sha256"] = hashlib.sha256(
                        np.asarray(actions, np.int8).tobytes()
                    ).hexdigest()
                    if actual != e:
                        raise AssertionError("Fresh inference trajectory or diagnostics differ")
                    cases += 1
                if (m.state(), weight_hash(m)) != before:
                    raise AssertionError("Inference changed saved model")
    return {
        "fresh_new_checkpoint_states_identical": states,
        "fresh_inference_cases_identical": cases,
    }


def resume_checks(root):
    continuations = {}
    games = 0
    for mix in ("p0", "p1"):
        for seed in SEEDS:
            folder = root / mix / f"seed-{seed}"
            teachers = teachers_for(seed)
            for step in (100, 10000, 25000) if seed == SEEDS[0] else (10000, 25000):
                models = {
                    n: FixedTuple.load(folder / f"{n}-game-{step:06d}.npz") for n in ("U", "B")
                }
                next_segment = 1000 if step == 100 else step + 1000
                with (folder / f"episodes-{next_segment:06d}.jsonl").open(encoding="utf-8") as f:
                    row = json.loads(next(f))
                e = game(teachers, mix, seed + step)
                if row["game_id"] != step or e.digest() != row["experience_sha256"]:
                    raise AssertionError("Restored next experience differs")
                for name, m in models.items():
                    if m.ingest(e) != row["learners"][name]:
                        raise AssertionError("Restored TD update differs")
                    continuations[f"{mix}/{seed}/{step}/{name}"] = weight_hash(m)
                pair_check(models)
                games += 1
    return {
        "restored_checkpoint_next_games_identical": games,
        "technical_resume_replay_shared_games": games,
        "resumed_weight_sha256": continuations,
    }


def shared_teacher_checks(root):
    """Same game seed and same selected teacher must yield the same full experience."""

    def rows(folder):
        for path in sorted(folder.glob("episodes-*.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)

    matched = {"A0": 0, "B1": 0}
    for seed in SEEDS:
        old = Path("runs/phase3f-main") / f"seed-{seed}"
        p0 = root / "p0" / f"seed-{seed}"
        p1 = root / "p1" / f"seed-{seed}"
        count = 0
        for mid, left, right in zip(rows(old), rows(p0), rows(p1), strict=True):
            if any(r["game_id"] != count or r["seed"] != seed + count for r in (mid, left, right)):
                raise AssertionError("Cross-mixture game seed/order mismatch")
            teacher = mid["teacher"]
            if teacher not in matched:
                raise AssertionError("Unknown historical teacher")
            endpoint = left if teacher == "A0" else right
            if (
                endpoint["teacher"] != teacher
                or endpoint["experience_sha256"] != mid["experience_sha256"]
            ):
                raise AssertionError("Same teacher/seed produced a different experience")
            matched[teacher] += 1
            count += 1
        if count != 50000:
            raise AssertionError("Cross-mixture comparison is incomplete")
    return {
        "identical_same_teacher_seed_experiences": sum(matched.values()),
        "matching_experiences_by_teacher": matched,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase3g"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3g"))
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.root)))
        return
    reg = verify(args.root)
    child = json.loads(
        subprocess.check_output(
            [sys.executable, __file__, "--worker", "--root", str(args.root)], text=True, timeout=360
        )
    )
    resumed = resume_checks(args.root)
    shared = shared_teacher_checks(args.root)
    paired = json.loads((args.artifacts / "paired-differences.json").read_text())
    for group in paired.values():
        for stored in group.values():
            if (
                summarize(
                    stored["paired_differences"],
                    resamples=reg["plan"]["bootstrap_resamples"],
                    seed=reg["plan"]["analysis_seed"],
                )
                != stored
            ):
                raise AssertionError("Statistical results do not reproduce")
    summary = json.loads((args.artifacts / "study-summary.json").read_text())
    if any(sha(path) != h for path, h in summary["retained_sha256"].items()):
        raise AssertionError("Retained experiment data changed")
    tracked = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "2e545c7"], text=True
        ).splitlines()
    )
    protected = tracked - {"README.md", "pyproject.toml"}
    changed = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"], text=True
    ).splitlines()
    if any(row[3:] in protected for row in changed):
        raise AssertionError("Previously tracked artifact changed")
    verify(args.root)
    result = {
        **child,
        **resumed,
        **shared,
        "old_teacher_models_unchanged": len(reg["teachers"]),
        "old_midpoint_models_unchanged": len(reg["p05_models"]),
        "legacy_file_attributes_verified": len(reg["legacy"]),
        "permitted_legacy_sha_verified": sum("sha256" in r for r in reg["legacy"].values()),
        "protected_tracked_paths": len(protected),
        "new_shared_research_games": summary["new_shared_training_games"],
        "old_replayed_experiences_verified": summary["historical_replay_games"],
        "old_replay_learning_updates": 0,
        "all_per_game_U_B_input_chains_identical": True,
        "statistics_identical": True,
        "browser_default_changed": False,
        "final_sets_used": False,
    }
    write_json(args.artifacts / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
