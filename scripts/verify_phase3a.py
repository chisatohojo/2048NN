"""Recheck preserved sources, checkpoint evaluation and fresh-process resume without final seeds."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from learning_2048_phase3a.model import load_extended
from learning_2048_phase3a.protocol import validate_plan, verify_registration
from learning_2048_phase14.experiment import evaluate, load_verified
from learning_2048_phase14.protocol import sha, write_json

FRESH_PROCESS = """
import hashlib,json,sys
from pathlib import Path
from learning_2048_phase3a.model import load_extended
root=Path(sys.argv[1])
result={}
for seed in [1300000000,1400000000,1500000000,1600000000,1700000000]:
    model=load_extended(root/f'seed-{seed}/game-050000.npz')
    episodes=[]
    for i in range(10):
        record=model.episode(seed+model.games,learning=True)
        episodes.append(hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest())
    result[str(seed)]={'weight_sha256':hashlib.sha256(model.weights.tobytes()).hexdigest(),
        'episodes':episodes,'games':model.games,'next_seed':seed+model.games,'alpha':model.config.alpha}
print(json.dumps(result))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3a"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3a/verification.json"))
    args = parser.parse_args()
    plan_path = Path("configs/phase3a-plan.json")
    plan = validate_plan(json.loads(plan_path.read_text()))
    registration = verify_registration(args.root, plan, plan_path)
    inventory = json.loads((args.root / "legacy-inventory.json").read_text())
    if any(sha(path) != checksum for path, checksum in inventory.items()):
        raise AssertionError("Old artifact changed")
    paths = [
        "src/learning_2048",
        "src/learning_2048_phase11",
        "src/learning_2048_phase12",
        "src/learning_2048_phase13",
        "src/learning_2048_phase14",
        "src/learning_2048_browser",
        "third_party",
        "uv.lock",
    ]
    if subprocess.check_output(["git", "diff", "a104b4e", "--", *paths], text=True):
        raise AssertionError("Game, learner, viewer, original assets or dependency lock changed")
    record = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", FRESH_PROCESS, str(args.root)], text=True, timeout=120
        )
    )
    gate = json.loads((args.root / "smoke-gate.json").read_text())
    for seed, result in record.items():
        expected = gate["seeds"][seed]
        if (
            result["weight_sha256"] != expected["final_weight_sha256"]
            or result["episodes"] != expected["episode_sha256"]
            or result["next_seed"] != expected["next_episode_seed"]
            or result["games"] != expected["final_games"]
            or result["alpha"] != expected["alpha"]
        ):
            raise AssertionError("Fresh-process continuation differs")
    new_games = old_games = 0
    for seed in plan["training_seeds"]:
        source = Path(registration["sources"][str(seed)]["model"])
        old_record = json.loads(source.with_name("checkpoint-050000.json").read_text())
        expected = old_record["episodes"]
        actual = evaluate(load_verified(source), [r["seed"] for r in expected])
        if actual != expected:
            raise AssertionError("Original 50k validation results no longer reproduce")
        old_games += len(expected)
        for game in plan["checkpoints"]:
            folder = args.root / f"seed-{seed}"
            path = folder / f"game-{game:06d}.npz"
            expected = json.loads((folder / f"checkpoint-{game:06d}.json").read_text())["episodes"]
            model = load_extended(path)
            before = hashlib.sha256(model.weights.tobytes()).hexdigest()
            actual = evaluate(model, [r["seed"] for r in expected])
            if actual != expected or before != hashlib.sha256(model.weights.tobytes()).hexdigest():
                raise AssertionError("New checkpoint inference differs after load")
            new_games += len(actual)
    result = {
        "legacy_files_sha256_verified": len(inventory),
        "legacy_code_and_viewer_unchanged": True,
        "fresh_process_resume_seeds": 5,
        "fresh_process_resume_games": 50,
        "fresh_process_weights_actions_rng_counters_alpha_identical": True,
        "legacy_50k_validation_games_identical": old_games,
        "new_checkpoint_validation_games_identical": new_games,
        "final_sets_used": False,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
