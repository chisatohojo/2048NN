"""Immutable manifests and inference-only factorial evaluation; no model writer."""

import hashlib
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3b.protocol import NEW_SEEDS, OLD_SEEDS
from learning_2048_phase3d.model import load_policy, rollout
from learning_2048_phase3d.protocol import baseline_folder
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase14.protocol import Guard, provenance, sha, write_json

SEEDS = OLD_SEEDS + NEW_SEEDS
CONDITIONS = {"A0": ["A", 0], "A1": ["A", 4096], "B0": ["B", 0], "B1": ["B", 4096]}
COEFFICIENTS = {
    "1_A1_minus_A0": [-1, 1, 0, 0],
    "2_B1_minus_B0": [0, 0, -1, 1],
    "3_B0_minus_A0": [-1, 0, 1, 0],
    "4_interaction": [1, -1, -1, 1],
}


def validate(plan):
    fixed = {
        "base_commit": "81cdc78",
        "learning_seeds": list(SEEDS),
        "model_games": 50000,
        "validation_seeds": [92000, 92499],
        "conditions": CONDITIONS,
        "contrast_coefficients": COEFFICIENTS,
        "primary_metric": "2048 reach rate",
        "primary_family_size": 4,
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261115,
        "max_steps": 2000,
        "timing_warmup_seed": 91900,
        "memory_mib": 768,
        "segment_seconds": 300,
        "numba_threads": 1,
        "max_recorded_evaluation_episodes": 20000,
        "learning_executions": 0,
        "model_selection": False,
        "final_sets_used": False,
        "multiplicity": "Bonferroni central98.75 intervals for four contrasts; "
        "nominal95 also reported",
    }
    if any(plan.get(k) != v for k, v in fixed.items()):
        raise ValueError("Only the fixed four-cell inference study is allowed")
    return plan


def source_hashes():
    paths = [
        *sorted(Path("src/learning_2048_phase3e").glob("*.py")),
        Path("scripts/experiment_phase3e.py"),
        Path("configs/phase3e-plan.json"),
    ]
    return {p.as_posix(): sha(p) for p in paths}


def model_path(group, seed):
    folder = baseline_folder(seed) if group == "A" else Path("runs/phase3d-main") / f"seed-{seed}"
    return folder / "game-050000.npz"


def legacy_inventory(root):
    safe = {"phase14", "phase3a", "phase3b", "phase3c", "phase3d", "phase3d-main", "phase2"}
    items = {}
    for parent in (Path("runs"), Path("artifacts")):
        for p in sorted(parent.rglob("*")):
            if not p.is_file() or p.resolve().is_relative_to(root.resolve()):
                continue
            st = p.stat()
            entry = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
            if p.parts[1] in safe:
                entry["sha256"] = sha(p)
            items[p.as_posix()] = entry
    return items


def check_legacy(items):
    for p, entry in items.items():
        st = Path(p).stat()
        if st.st_size != entry["size"] or st.st_mtime_ns != entry["mtime_ns"]:
            raise AssertionError("Protected legacy file changed: " + p)
        if "sha256" in entry and sha(p) != entry["sha256"]:
            raise AssertionError("Permitted legacy hash changed: " + p)


def register(root, plan):
    if root.exists():
        raise FileExistsError(root)
    old = legacy_inventory(root)
    models = {}
    for group in ("A", "B"):
        for seed in SEEDS:
            path = model_path(group, seed)
            model = load_policy(path)
            if (
                model.games != 50000
                or model.config.seed != seed
                or model.config.max_steps != 2000
                or model.config.alpha != 0.1
                or model.config.symmetry is not False
            ):
                raise AssertionError("Wrong saved source model")
            if group == "B" and model.config.bonus != 4096:
                raise AssertionError("Wrong learned reward condition")
            models[f"{group}/{seed}"] = {
                "path": path.as_posix(),
                "model_sha256": sha(path),
                "weight_sha256": weight_hash(model),
                "training_config": asdict(model.config),
                "training_state": {
                    k: v for k, v in model.__dict__.items() if k not in ("config", "weights")
                },
            }
    root.mkdir(parents=True)
    write_json(
        root / "registration.json",
        {
            "plan": plan,
            "source": source_hashes(),
            "runtime": provenance(),
            "models": models,
            "legacy": old,
            "final_dataset_content_reads": 0,
        },
    )


def verify(root, plan):
    reg = json.loads((root / "registration.json").read_text())
    if reg["plan"] != plan or reg["source"] != source_hashes() or reg["runtime"] != provenance():
        raise AssertionError("Frozen study conditions/source/runtime changed")
    check_legacy(reg["legacy"])
    return reg


def archive_episodes(condition, seed):
    if condition == "A0":
        path = Path("runs/phase3d-main/A") / f"seed-{seed}.json"
    elif condition == "B1":
        path = Path("runs/phase3d-main") / f"seed-{seed}/checkpoint-050000.json"
    else:
        return None
    episodes = json.loads(path.read_text())["episodes"]
    if [e["seed"] for e in episodes] != list(range(92000, 92500)):
        raise AssertionError("Phase3D anchor domain differs")
    return episodes


def run(root, plan, registration):
    for seed in SEEDS:
        for condition, (group, bonus) in CONDITIONS.items():
            folder = root / condition
            folder.mkdir(exist_ok=True)
            raw_path = folder / f"seed-{seed}.jsonl"
            result_path = folder / f"seed-{seed}.json"
            source = registration["models"][f"{group}/{seed}"]
            if result_path.exists():
                r = json.loads(result_path.read_text())
                if r["raw_sha256"] != sha(raw_path) or r["source"] != source:
                    raise AssertionError("Existing cell differs; preserve and stop")
                continue
            if raw_path.exists():
                raise ValueError("Partial inference log retained; use a new root")
            model = load_policy(Path(source["path"]))
            policy = InferencePolicy.from_model(model, inference_bonus=bonus)
            before = weight_hash(model), asdict(model.config), policy.training_state_json
            identity = policy.identity()
            if (
                identity["training_config"] != source["training_config"]
                or identity["training_state"] != source["training_state"]
                or identity["source_weight_sha256"] != source["weight_sha256"]
            ):
                raise AssertionError("Source identity does not match registration")
            anchor = archive_episodes(condition, seed)
            policy.episode(plan["timing_warmup_seed"])
            guard = Guard(plan)
            seconds = reference_seconds = 0.0
            episodes = []
            started = perf_counter()
            with raw_path.open("x", encoding="utf-8") as log:
                try:
                    for i, game_seed in enumerate(range(92000, 92500)):
                        tick = perf_counter()
                        e = policy.episode(game_seed)
                        seconds += perf_counter() - tick
                        if anchor is not None:
                            tick = perf_counter()
                            reference = rollout(
                                model, game_seed, bonus=bonus, learning=False, diagnostics=True
                            )
                            reference_seconds += perf_counter() - tick
                            if e != reference:
                                raise AssertionError("Complete legacy action trajectory differs")
                        actions = e.pop("actions")
                        e["action_counts"] = np.bincount(actions, minlength=4).tolist()
                        if anchor is not None and e != anchor[i]:
                            raise AssertionError(
                                "Phase3D saved episode differs; no legacy fix allowed"
                            )
                        e["action_sha256"] = hashlib.sha256(
                            np.asarray(actions, np.int8).tobytes()
                        ).hexdigest()
                        if e["td_abs_mean"] != 0 or e["bonus_reward"] != bonus * int(e["won"]):
                            raise AssertionError("Inference reward or no-update invariant failed")
                        log.write(
                            json.dumps(
                                {
                                    "condition": condition,
                                    "learning_seed": seed,
                                    "model_sha256": source["model_sha256"],
                                    "weight_sha256": source["weight_sha256"],
                                    "inference_bonus": bonus,
                                    "episode": e,
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        episodes.append(e)
                        if i % 50 == 0:
                            log.flush()
                            guard.check()
                    if before != (
                        weight_hash(model),
                        asdict(model.config),
                        json.dumps(
                            {
                                k: v
                                for k, v in model.__dict__.items()
                                if k not in ("config", "weights")
                            },
                            sort_keys=True,
                        ),
                    ):
                        raise AssertionError("Source model state/config changed")
                    if (
                        hashlib.sha256(policy.weights.tobytes()).hexdigest()
                        != source["weight_sha256"]
                        or policy.weights.flags.writeable
                    ):
                        raise AssertionError("Read-only weights changed")
                    guard.check()
                except BaseException:
                    log.write(
                        json.dumps({"event": "aborted", "traceback": traceback.format_exc()}) + "\n"
                    )
                    raise
            write_json(
                result_path,
                {
                    "condition": condition,
                    "learning_seed": seed,
                    "source": source,
                    "policy_identity": identity,
                    "raw_sha256": sha(raw_path),
                    "episodes": episodes,
                    "inference_seconds": seconds,
                    "reference_seconds": reference_seconds,
                    "wall_seconds": perf_counter() - started,
                    "peak_rss_bytes": guard.peak,
                    "legacy_full_trajectories_identical": 500 if anchor is not None else 0,
                    "phase3d_saved_episodes_identical": 500 if anchor is not None else 0,
                    "learning_executions": 0,
                },
            )
            print(
                f"{condition} seed={seed} win={np.mean([e['won'] for e in episodes]):.1%} "
                f"seconds={seconds:.2f}",
                flush=True,
            )
