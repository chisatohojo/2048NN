"""Preregister exactly 30 immutable models, source, seeds, and prior artifact inventory."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from learning_2048_phase3d.model import load_policy
from learning_2048_phase3e.experiment import check_legacy, legacy_inventory, model_path
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3f.experiment import SEEDS, TEACHER_SEEDS
from learning_2048_phase3f.model import FixedTuple
from learning_2048_phase14.protocol import provenance, sha, write_json

FINAL_SEEDS = tuple(range(5000000, 5001000))
BONUSES = {"A": 0, "B": 4096, "C": 4096}
SOURCE_PATHS = (
    "src/learning_2048_phase4/__init__.py",
    "src/learning_2048_phase4/inference.py",
    "src/learning_2048_phase4/statistics.py",
    "src/learning_2048_phase4/protocol.py",
    "scripts/prepare_phase4.py",
    "scripts/experiment_phase4.py",
    "scripts/analyze_phase4.py",
    "scripts/verify_phase4.py",
    "docs/phase4-preregistration.md",
)
MANIFEST = Path("configs/phase4-preregistration.json")


def sources():
    paths = set(SOURCE_PATHS)
    paths.update(p.as_posix() for p in Path("src").rglob("*.py"))
    return {p: sha(p) for p in sorted(paths)}


def path_for(condition, index):
    if condition in ("A", "B"):
        return model_path(condition, TEACHER_SEEDS[index])
    if condition == "C":
        return Path("runs/phase3f-main") / f"seed-{SEEDS[index]}" / "B-game-050000.npz"
    raise ValueError("Unknown registered condition")


def load(condition, index):
    path = path_for(condition, index)
    model = FixedTuple.load(path) if condition == "C" else load_policy(path)
    if model.games != 50000 or model.config.max_steps != 2000:
        raise ValueError("Missing or incorrect 50k model")
    expected = SEEDS[index] if condition == "C" else TEACHER_SEEDS[index]
    if model.config.seed != expected:
        raise ValueError("Incorrect model seed or pairing")
    if condition in ("B", "C") and model.config.bonus != 4096:
        raise ValueError("Incorrect training bonus")
    if condition == "A" and getattr(model.config, "bonus", 0) != 0:
        raise ValueError("Incorrect baseline training bonus")
    return model


def prepare():
    if MANIFEST.exists() or Path("runs/phase4-final").exists():
        raise FileExistsError("Existing preregistration or final run must be preserved")
    if (
        subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], text=True).strip()
        != "d9beec9"
    ):
        raise ValueError("Expected Phase 3G base commit")
    scan = subprocess.run(
        [
            "rg",
            "-l",
            "--no-ignore",
            "--no-messages",
            r'"(seed|game_seed|episode_seed)"\s*:\s*5000[0-9]{3}\b',
            "runs",
            "artifacts",
            "-g",
            "*.json",
            "-g",
            "*.jsonl",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if scan.returncode != 1 or scan.stdout:
        raise ValueError("Proposed final seed appears in a recorded seed field, or scan failed")
    models = {}
    for condition in BONUSES:
        for i in range(10):
            m = load(condition, i)
            policy = InferencePolicy.from_model(m, inference_bonus=BONUSES[condition])
            path = path_for(condition, i)
            models[f"{condition}/{i}"] = {
                "path": path.as_posix(),
                "file_sha256": sha(path),
                "policy": policy.identity(),
                "training_config": asdict(m.config),
            }
    old = legacy_inventory(Path("runs/phase4-final"))
    safe = {"phase3e", "phase3f", "phase3f-main", "phase3f-smoke", "phase3g"}
    for path, entry in old.items():
        if Path(path).parts[1] in safe or Path(path).suffix.lower() in {
            ".npz",
            ".pt",
            ".pth",
            ".pkl",
            ".zip",
            ".ckpt",
            ".safetensors",
        }:
            entry["sha256"] = sha(path)
    ledger = {p.as_posix(): sha(p) for p in sorted(Path("configs").glob("*.json"))}
    write_json(
        MANIFEST,
        {
            "schema": "phase4-one-shot-v1",
            "base_commit": "d9beec9",
            "game_seeds": list(FINAL_SEEDS),
            "models": models,
            "source_sha256": sources(),
            "legacy": old,
            "prior_config_sha256": ledger,
            "runtime": provenance(),
            "primary": "B minus A, 2048 rate; ten paired learning seeds",
            "secondary": "C minus B; exploratory; 2-comparison Bonferroni sensitivity",
            "analysis_seed": 20261119,
            "bootstrap_resamples": 10000,
            "practical_threshold": 0.05,
            "max_steps": 2000,
            "error_rule": "fail closed; preserve partial logs; no retry or reselection",
            "final_games_before_registration": 0,
            "seed_field_scan": {
                "directories": ["runs", "artifacts"],
                "include_gitignored": True,
                "matching_files": 0,
                "fields": ["seed", "game_seed", "episode_seed"],
            },
        },
    )


def verify():
    r = json.loads(MANIFEST.read_text())
    if (
        r["schema"] != "phase4-one-shot-v1"
        or r["base_commit"] != "d9beec9"
        or r["game_seeds"] != list(FINAL_SEEDS)
        or r["source_sha256"] != sources()
        or r["runtime"] != provenance()
        or r["analysis_seed"] != 20261119
        or r["bootstrap_resamples"] != 10000
        or r["practical_threshold"] != 0.05
    ):
        raise ValueError("Frozen preregistration/source/runtime mismatch")
    for path, h in r["prior_config_sha256"].items():
        if sha(path) != h:
            raise ValueError("Prior seed ledger changed")
    check_legacy(r["legacy"])
    for condition in BONUSES:
        for i in range(10):
            info = r["models"][f"{condition}/{i}"]
            m = load(condition, i)
            if (
                info["path"] != path_for(condition, i).as_posix()
                or info["file_sha256"] != sha(info["path"])
                or info["policy"]
                != InferencePolicy.from_model(m, inference_bonus=BONUSES[condition]).identity()
            ):
                raise ValueError("Registered model changed")
    return r


def verify_committed():
    if subprocess.check_output(["git", "status", "--porcelain=v1"], text=True):
        raise ValueError("Preregistration commit must have a clean working tree")
    parent = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD^"], text=True).strip()
    if parent != "d9beec9":
        raise ValueError("HEAD must be the preregistration commit directly after the base")
    raw = subprocess.check_output(["git", "show", f"HEAD:{MANIFEST.as_posix()}"])
    if json.loads(raw) != json.loads(MANIFEST.read_text()):
        raise ValueError("Committed preregistration differs")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
