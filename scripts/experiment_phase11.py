"""Predeclared pilot gate, three-seed learning and held-out A/B/C/D comparison."""

import argparse
import hashlib
import json
from pathlib import Path

from learning_2048.training.checkpoint import load_checkpoint
from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import configure_cpu, write_json
from learning_2048_phase11.agent import ExperimentConfig
from learning_2048_phase11.diagnostics import SB3Policy, rollout
from learning_2048_phase11.training import load_selected, research_provenance, train_masked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "train", "final"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase11"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase11-plan.json"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if len(plan["training_seeds"]) < 3 or len(set(plan["training_seeds"])) != len(
        plan["training_seeds"]
    ):
        parser.error("At least three distinct training seeds are required")
    if plan["pilot_steps"] + len(plan["training_seeds"]) * plan["steps_per_seed"] > min(
        plan["total_training_step_cap"], 100000
    ):
        parser.error("Aggregate training budget exceeds the cap")
    args.root.mkdir(parents=True, exist_ok=True)
    configure_cpu(2)
    plan_hash = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    validation = tuple(plan["validation_seeds"])
    if args.stage == "pilot":
        cfg = ExperimentConfig(
            TrainConfig(
                seed=plan["pilot_seed"], total_timesteps=plan["pilot_steps"], eval_freq=2500
            ),
            validation,
        )
        summary = train_masked(cfg, args.root / "pilot")
        metrics = summary["latest_validation"]
        passed = (
            metrics["invalid_moves"] == 0 and metrics["end_reasons"].get("invalid_streak", 0) == 0
        )
        write_json(
            args.root / "gate.json",
            {
                "passed": passed,
                "plan_sha256": plan_hash,
                "runtime": research_provenance(),
                "evidence": metrics,
            },
        )
        if not passed:
            raise SystemExit(
                "Pilot did not resolve invalid-action stagnation; longer runs are forbidden"
            )
    elif args.stage == "train":
        gate = json.loads((args.root / "gate.json").read_text())
        if (
            not gate["passed"]
            or gate["plan_sha256"] != plan_hash
            or gate["runtime"] != research_provenance()
        ):
            raise ValueError("A passing pilot with matching plan and source is required")
        for seed in plan["training_seeds"]:
            cfg = ExperimentConfig(
                TrainConfig(seed=seed, total_timesteps=plan["steps_per_seed"]), validation
            )
            train_masked(cfg, args.root / f"seed-{seed}")
    else:
        destination = args.root / "final"
        destination.mkdir(exist_ok=False)
        seeds = list(
            range(plan["final_seed_start"], plan["final_seed_start"] + plan["final_games"])
        )
        if not seeds or any(not 30000 <= s < 100000 for s in seeds):
            raise ValueError("New final seeds must be reserved inside [30000, 100000)")
        # Freeze every B checkpoint hash before observing any held-out episode.
        pointers = {
            str(seed): json.loads((args.root / f"seed-{seed}/best.json").read_text())
            for seed in plan["training_seeds"]
        }
        write_json(
            destination / "selection.json",
            {"plan_sha256": plan_hash, "models": pointers, "seeds": seeds},
        )
        a, config, _ = load_checkpoint(Path("runs/phase1-initial-resumed/best.json"))
        cases = [
            ("A-original", SB3Policy(a), "unmasked"),
            ("C-random", None, "random"),
            ("D-legal-random", None, "legal_random"),
        ]
        for seed in plan["training_seeds"]:
            cases.append(
                (f"B-{seed}", load_selected(args.root / f"seed-{seed}/best.json"), "masked")
            )
        for name, policy, mode in cases:
            result = rollout(policy, config, seeds, mode=mode)
            write_json(destination / f"{name}.json", result)
            print(name, json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
