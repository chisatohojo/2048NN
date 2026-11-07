"""Collect compact evidence from retained Phase 1 runs without copying models or full logs."""

import argparse
import hashlib
import json
from pathlib import Path

from learning_2048.training.checkpoint import inspect_checkpoint
from learning_2048.training.runtime import write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/phase1/experiment-summary.json")
    )
    args = parser.parse_args()
    stages = {}
    log_hashes = {}
    for name in ("phase1-smoke", "phase1-initial", "phase1-initial-resumed"):
        run = Path("runs") / name
        summary = read_json(run / "summary.json")
        for key in ("best_checkpoint", "latest_checkpoint"):
            summary[key] = Path(summary[key]).relative_to(Path.cwd()).as_posix()
        stages[name] = {
            "config": read_json(run / "config.json"),
            "summary": summary,
            "validation": [
                {
                    key: record[key]
                    for key in (
                        "timesteps",
                        "summary",
                        "gradient_updates",
                        "exploration_rate",
                        "train_loss",
                    )
                }
                for record in read_lines(run / "validation.jsonl")
            ],
        }
        for name in ("episodes.jsonl", "validation.jsonl", "events.jsonl", "summary.json"):
            path = run / name
            log_hashes[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    initial_episodes = read_lines(Path("runs/phase1-initial/episodes.jsonl"))
    initial_episodes += read_lines(Path("runs/phase1-initial-resumed/episodes.jsonl"))
    chosen, manifest, _ = inspect_checkpoint(Path("runs/phase1-initial-resumed/best.json"))
    final = {}
    for name in ("dqn", "random"):
        path = Path(f"runs/phase1-final-{name}.json")
        data = read_json(path)
        final[name] = {"summary": data["summary"], "seeds": data["seeds"]}
        log_hashes[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    baseline = Path("artifacts/baselines/phase0-random-100.json")
    result = {
        "schema_version": 1,
        "phase0_commit": "071ca15",
        "stages": stages,
        "initial_combined": {
            "training_steps": 20000,
            "elapsed_seconds": sum(
                stages[name]["summary"]["elapsed_seconds"]
                for name in ("phase1-initial", "phase1-initial-resumed")
            ),
            "completed_episodes": len(initial_episodes),
            "mean_score": sum(e["score"] for e in initial_episodes) / len(initial_episodes),
            "max_tile": max(e["max_tile"] for e in initial_episodes),
            "achievement_2048_rate": sum(e["won"] for e in initial_episodes)
            / len(initial_episodes),
            "truncated_episodes": sum(e["truncated"] for e in initial_episodes),
        },
        "selected_checkpoint": chosen.relative_to(Path.cwd()).as_posix(),
        "selected_step": manifest["timesteps"],
        "selected_model_sha256": manifest["files"]["model.zip"],
        "runtime": manifest["runtime"],
        "final": final,
        "retained_logs_sha256": log_hashes,
        "phase0_baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result["initial_combined"], indent=2))


if __name__ == "__main__":
    main()
