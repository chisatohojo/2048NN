"""Save compact diagnostic/comparison evidence; preserve every model and full log in runs/."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from learning_2048.training.runtime import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase11"))
    parser.add_argument("--diagnostic", type=Path, default=Path("runs/phase11-diagnostic"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase11"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = read(args.diagnostic / "phase1-inventory.json")
    if not all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in inventory.items()
    ):
        raise ValueError("A retained Phase 1 artifact changed")
    historical = read(args.diagnostic / "historical.json")
    old = read(Path("runs/phase1-final-dqn.json"))
    for a, b in zip(historical["episodes"], old["episodes"], strict=True):
        for field in (
            "seed",
            "score",
            "max_tile",
            "won",
            "length",
            "invalid_moves",
            "terminated",
            "truncated",
            "truncation_reason",
            "learning_return",
        ):
            if a[field] != b[field]:
                raise ValueError(f"Phase 1 historical replay mismatch: {field}")
    diagnosis = {
        "base_commit": "7cfc979",
        "historical_summary": historical["summary"],
        "audit": read(args.diagnostic / "audit.json"),
        "historical_episodes": historical["episodes"],
        "phase1_inventory_sha256": inventory,
        "phase1_files_unchanged": True,
    }
    write_json(args.output / "diagnosis.json", diagnosis)
    selection = read(args.root / "final/selection.json")
    results = {
        p.stem: read(p)["summary"]
        for p in sorted((args.root / "final").glob("*.json"))
        if p.name != "selection.json"
    }
    stages = {}
    for name in ("pilot", "seed-30000000", "seed-40000000", "seed-50000000"):
        directory = args.root / name
        records = [
            json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()
        ]
        episodes = [
            json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()
        ]
        losses = [
            json.loads(line) for line in (directory / "updates.jsonl").read_text().splitlines()
        ]
        stages[name] = {
            "summary": read(directory / "summary.json"),
            "config": read(directory / "config.json"),
            "validation": [
                {
                    "step": r["step"],
                    "mean_score": r["summary"]["mean_score"],
                    "max_tile": r["summary"]["max_tile"],
                    "truncation_rate": r["summary"]["truncation_rate"],
                }
                for r in records
            ],
            "training": {
                "completed_episodes": len(episodes),
                "invalid_moves": sum(e["invalid_moves"] for e in episodes),
                "max_tile": max(e["max_tile"] for e in episodes),
                "mean_score": float(np.mean([e["score"] for e in episodes])),
                "loss_min": min(v["loss"] for v in losses),
                "loss_max": max(v["loss"] for v in losses),
                "loss_last": losses[-1]["loss"],
            },
        }
    means = [value["mean_score"] for key, value in results.items() if key.startswith("B-")]
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for root in (args.root, args.diagnostic)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    comparison = {
        "base_commit": "7cfc979",
        "selection": selection,
        "results": results,
        "stages": stages,
        "pilot_gate": read(args.root / "gate.json"),
        "B_seed_mean_score": float(np.mean(means)),
        "B_seed_score_sample_std": float(np.std(means, ddof=1)),
        "total_training_steps": sum(v["summary"]["steps"] for v in stages.values()),
        "total_training_seconds": sum(v["summary"]["elapsed_seconds"] for v in stages.values()),
        "full_artifact_sha256": hashes,
    }
    write_json(args.output / "comparison.json", comparison)
    print(
        json.dumps(
            {
                "B_mean": comparison["B_seed_mean_score"],
                "B_seed_sample_std": comparison["B_seed_score_sample_std"],
                "training_steps": comparison["total_training_steps"],
                "training_seconds": comparison["total_training_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
