"""Replay the committed baseline and compare every deterministic metric."""

import argparse
import json
from pathlib import Path

from learning_2048.evaluation import evaluate


def deterministic(result):
    return {
        "schema_version": result["schema_version"],
        "config": result["config"],
        "runtime": {
            key: result["runtime"][key] for key in ("python", "numpy", "gymnasium", "source_sha256")
        },
        "summary": {
            key: value
            for key, value in result["summary"].items()
            if key not in ("elapsed_seconds", "steps_per_second")
        },
        "episodes": [
            {key: value for key, value in episode.items() if key != "elapsed_seconds"}
            for episode in result["episodes"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts/baselines/phase0-random-100.json",
    )
    args = parser.parse_args()
    expected = json.loads(args.baseline.read_text(encoding="utf-8"))
    config = expected["config"]
    actual = evaluate(
        config["seeds"],
        agent_seed_offset=config["agent_seed_offset"],
        max_steps=config["max_steps"],
    )
    # Phase 0 hashed every Python file then present. Verify those exact paths;
    # additional phase implementations must not invalidate its immutable baseline.
    actual["runtime"]["source_sha256"] = {
        path: actual["runtime"]["source_sha256"].get(path)
        for path in expected["runtime"]["source_sha256"]
    }
    if deterministic(actual) != deterministic(expected):
        raise SystemExit("Baseline mismatch (timings and platform are excluded)")
    print(f"Baseline reproduced: {len(actual['episodes'])} games; all deterministic fields match")


if __name__ == "__main__":
    main()
