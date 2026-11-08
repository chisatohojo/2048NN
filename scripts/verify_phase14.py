"""Recheck old hashes/validation policies and new saved models without final-set access."""

import argparse
import json
import subprocess
from pathlib import Path

from learning_2048.env import Game2048Env
from learning_2048.training.runtime import configure_cpu
from learning_2048_phase11.diagnostics import rollout
from learning_2048_phase13.experiment import load_verified as load_dqn
from learning_2048_phase14.experiment import evaluate, load_verified
from learning_2048_phase14.protocol import sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase14"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase14/verification.json"))
    args = parser.parse_args()
    inventory = json.loads((args.root / "legacy-inventory.json").read_text())
    if any(sha(p) != h for p, h in inventory.items()):
        raise AssertionError("Old artifact changed")
    old_paths = [
        "src/learning_2048",
        "src/learning_2048_phase11",
        "src/learning_2048_phase12",
        "src/learning_2048_phase13",
        "third_party",
        "tests/test_original_parity.py",
    ]
    changed = subprocess.check_output(["git", "diff", "c808612", "--", *old_paths], text=True)
    if changed:
        raise AssertionError("Existing game or DQN changed")
    configure_cpu(2)
    old_games = new_games = trajectory_games = 0
    for folder in sorted(Path("runs/phase13").glob("seed-*")):
        reference = json.loads((folder / "validation-000100000.json").read_text())
        for name in ("baseline", "log2", "double"):
            model, _ = load_dqn(folder / f"{name}-000100000.pt", expected_condition=name)
            actual = rollout(model, model.config.train, list(range(61000, 61050)), mode="masked")
            if actual["episodes"] != reference[name]["episodes"]:
                raise AssertionError("Historical validation inference changed")
            old_games += len(actual["episodes"])
    for path in sorted(args.root.glob("seed-*/game-*.npz")):
        model = load_verified(path)
        reference = json.loads(
            path.with_name(path.name.replace("game-", "checkpoint-"))
            .with_suffix(".json")
            .read_text()
        )
        seeds = [e["seed"] for e in reference["episodes"]]
        if evaluate(model, seeds) != reference["episodes"]:
            raise AssertionError("New saved model inference differs")
        new_games += len(seeds)
        if model.games == 50000:
            for seed in seeds[:10]:
                result = model.episode(seed)
                env = Game2048Env()
                env.reset(seed=seed)
                for action in result["actions"]:
                    _, _, ended, _, info = env.step(action)
                    if not info["moved"]:
                        raise AssertionError("Trained kernel selected an illegal move")
                if (
                    env.score != result["score"]
                    or info["max_tile"] != result["max_tile"]
                    or ended != result["terminated"]
                    or info["won"] != result["won"]
                ):
                    raise AssertionError("Trained trajectory diverges from original environment")
                trajectory_games += 1
    record = {
        "legacy_files_sha256_verified": len(inventory),
        "old_source_unchanged": True,
        "phase13_validation_games_identical": old_games,
        "phase14_saved_inference_games_identical": new_games,
        "trained_games_replayed_in_original_environment": trajectory_games,
        "past_final_sets_used": False,
        "reserved_final_used": False,
    }
    write_json(args.output, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
