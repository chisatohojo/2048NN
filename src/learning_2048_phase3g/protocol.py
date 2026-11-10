"""Immutable Phase 3G protocol and protection of earlier outcomes."""

import json
from pathlib import Path

from learning_2048_phase3e.experiment import check_legacy, legacy_inventory, model_path
from learning_2048_phase3f.experiment import SEEDS, TEACHER_SEEDS
from learning_2048_phase14.protocol import provenance, sha, write_json

CONDITIONS = {"U0": ["U", 0], "U1": ["U", 4096], "B0": ["B", 0], "B1": ["B", 4096]}
MIXES = ("p0", "p05", "p1")
COMPARISONS = tuple(
    [f"{p}_B0_minus_U0" for p in MIXES]
    + [f"{p}_B1_minus_U1" for p in MIXES]
    + ["interaction_infer0_p1_minus_p0", "interaction_infer4096_p1_minus_p0"]
)


def plan():
    p = json.loads(Path("configs/phase3g-plan.json").read_text())
    fixed = {
        "base_commit": "2e545c7",
        "learning_seeds": list(SEEDS),
        "teacher_seeds": list(TEACHER_SEEDS),
        "teacher_B1_probabilities": {"p0": 0.0, "p05": 0.5, "p1": 1.0},
        "new_training_conditions": ["p0", "p1"],
        "update_bonuses": {"U": 0, "B": 4096},
        "evaluation_conditions": CONDITIONS,
        "games_per_seed": 50000,
        "maximum_new_shared_training_games": 1000000,
        "checkpoints": [10000, 25000, 50000],
        "smoke_games_included_per_new_condition": 100,
        "validation_seeds": [94000, 94499],
        "evaluation_warmup_seed": 94500,
        "evaluation_checkpoint": 50000,
        "primary_comparisons": list(COMPARISONS),
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261117,
        "numba_threads_per_process": 1,
        "memory_mib_per_process": 768,
        "segment_games": 1000,
        "segment_seconds": 300,
        "model_selection": False,
        "final_sets_used": False,
    }
    if any(p.get(k) != v for k, v in fixed.items()):
        raise ValueError("Phase 3G conditions are fixed")
    return p


def source_hashes():
    paths = [
        *Path("src/learning_2048_phase3g").glob("*.py"),
        Path("scripts/experiment_phase3g.py"),
        Path("scripts/analyze_phase3g.py"),
        Path("configs/phase3g-plan.json"),
        Path("docs/phase3g-protocol.md"),
    ]
    return {p.as_posix(): sha(p) for p in sorted(paths)}


def register(root):
    if root.exists():
        raise FileExistsError(root)
    old = legacy_inventory(root)
    for path, entry in old.items():
        if Path(path).parts[1] in {"phase3e", "phase3f", "phase3f-main", "phase3f-smoke"}:
            entry["sha256"] = sha(path)  # These roots contain no final-set outcomes.
    teachers, baseline = {}, {}
    for index, seed in enumerate(SEEDS):
        for group in ("A", "B"):
            path = model_path(group, TEACHER_SEEDS[index])
            teachers[f"{group}/{seed}"] = {"path": path.as_posix(), "sha256": sha(path)}
        for learner in ("U", "B"):
            path = Path("runs/phase3f-main") / f"seed-{seed}" / f"{learner}-game-050000.npz"
            baseline[f"{learner}/{seed}"] = {"path": path.as_posix(), "sha256": sha(path)}
    root.mkdir(parents=True)
    write_json(
        root / "registration.json",
        {
            "plan": plan(),
            "source": source_hashes(),
            "runtime": provenance(),
            "legacy": old,
            "teachers": teachers,
            "p05_models": baseline,
            "final_content_reads": 0,
        },
    )


def verify(root):
    r = json.loads((root / "registration.json").read_text())
    if r["plan"] != plan() or r["source"] != source_hashes() or r["runtime"] != provenance():
        raise AssertionError("Frozen Phase 3G plan/source/runtime changed")
    check_legacy(r["legacy"])
    for group in ("teachers", "p05_models"):
        for item in r[group].values():
            if sha(item["path"]) != item["sha256"]:
                raise AssertionError("Protected model changed")
    return r
