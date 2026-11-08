"""Manifest fixed before learning; no content reads of historical final data."""

import json
from pathlib import Path

from learning_2048_phase3b.protocol import NEW_SEEDS, OLD_SEEDS
from learning_2048_phase14.protocol import provenance, sha, write_json

SEEDS = OLD_SEEDS + NEW_SEEDS
SAFE_ROOTS = {"phase14", "phase3a", "phase3b", "phase3c"}


def validate(plan):
    expected = {
        "base_commit": "5c8f162",
        "training_seeds": list(SEEDS),
        "bonus": 4096,
        "checkpoints": [10000, 25000, 50000],
        "validation_seeds": [92000, 92499],
        "diagnosis_seeds": [81000, 81199],
        "smoke_seed": 1800000000,
        "smoke_games": 100,
        "alpha": 0.1,
        "gamma": 1.0,
        "max_steps": 2000,
        "symmetry": False,
        "numba_threads": 1,
        "memory_mib": 768,
        "segment_seconds": 1200,
        "max_projected_seconds": 7200,
        "main_learning_games": 500000,
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261114,
        "practical_improvement": 0.05,
        "value_abs_limit": 1e8,
        "weight_abs_limit": 1e7,
        "final_sets_used": False,
        "primary": "B4096 minus A0 50k 2048 rate, one paired comparison; "
        "t95 df9 and crossed bootstrap95",
        "decision": "positive support if both lower>0; practical support if both lower>=0.05; "
        "report uncertainty otherwise",
        "continuation_gate": "technical correctness, resource and numeric limits only; "
        "no score gate",
        "final_data_access": "no reads; metadata-only legacy protection outside "
        "N-Tuple training/validation roots",
    }
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("Fixed reward, seeds, conditions and analysis must remain unchanged")
    low, high = plan["validation_seeds"]
    excluded = plan["forbidden_final_ranges"] + plan["other_used_ranges"]
    if any(low <= b and a <= high for a, b in excluded):
        raise ValueError("Fresh validation overlaps historical/reserved seed domains")
    if any(s <= high and low <= s + 99999 for s in SEEDS):
        raise ValueError("Training and validation overlap")
    return plan


def source_hashes():
    paths = [
        *sorted(Path("src/learning_2048_phase3d").glob("*.py")),
        Path("scripts/experiment_phase3d.py"),
        Path("configs/phase3d-plan.json"),
    ]
    return {p.as_posix(): sha(p) for p in paths}


def baseline_folder(seed):
    return Path("runs/phase3a" if seed in OLD_SEEDS else "runs/phase3b") / f"seed-{seed}"


def inventory():
    # Only attrs for unrestricted legacy directories, including final datasets.
    result = {}
    for parent in (Path("runs"), Path("artifacts")):
        for p in sorted(parent.rglob("*")):
            if (
                p.is_file()
                and not p.is_relative_to(Path("runs/phase3d"))
                and not p.is_relative_to(Path("artifacts/phase3d"))
            ):
                st = p.stat()
                item = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
                if len(p.parts) > 1 and p.parts[1] in SAFE_ROOTS:
                    item["sha256"] = sha(p)
                result[p.as_posix()] = item
    return result


def check_legacy(items):
    for path, item in items.items():
        st = Path(path).stat()
        if st.st_size != item["size"] or st.st_mtime_ns != item["mtime_ns"]:
            raise AssertionError("Protected legacy file attributes changed: " + path)
        if "sha256" in item and sha(path) != item["sha256"]:
            raise AssertionError("Protected permitted-content hash changed: " + path)


def register(root, plan):
    if root.exists():
        raise FileExistsError(root)
    old = inventory()
    root.mkdir(parents=True)
    write_json(
        root / "registration.json",
        {
            "plan": plan,
            "runtime": provenance(),
            "source": source_hashes(),
            "legacy": old,
            "final_dataset_content_reads": 0,
        },
    )


def verify(root, plan):
    r = json.loads((root / "registration.json").read_text())
    if r["plan"] != plan or r["runtime"] != provenance() or r["source"] != source_hashes():
        raise ValueError("Frozen source/runtime/conditions changed")
    check_legacy(r["legacy"])
    return r
