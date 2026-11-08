"""Smoke, preregistered five-seed paired study, and one sealed final evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import configure_cpu, write_json
from learning_2048_phase11.diagnostics import rollout
from learning_2048_phase12.experiment import load_verified, paired_run
from learning_2048_phase12.protocol import HISTORICAL_SPLITS, provenance, validate_plan
from learning_2048_phase12.statistics import episode_metrics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "final"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase12"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase12-plan.json"))
    args = parser.parse_args()
    plan = validate_plan(read(args.plan))
    plan_hash = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    args.root.mkdir(parents=True, exist_ok=True)
    configure_cpu(plan["cpu_threads"])
    validation = list(
        range(plan["validation_start"], plan["validation_start"] + plan["validation_games"])
    )
    limits = {
        "memory_mib": plan["memory_limit_mib"],
        "growth_mib": plan["memory_growth_limit_mib"],
        "seconds": plan["seconds_per_pair"],
    }
    if args.stage == "smoke":
        inventory = {
            p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for parent in (Path("runs"), Path("artifacts"))
            for p in sorted(parent.rglob("*"))
            if p.is_file() and not any(part.startswith("phase12") for part in p.parts)
        }
        write_json(args.root / "legacy-inventory.json", inventory)
        write_json(
            args.root / "preregistered.json",
            {
                "plan": plan,
                "plan_sha256": plan_hash,
                "runtime": provenance(),
                "historical_evaluation_splits": HISTORICAL_SPLITS,
            },
        )
        config = TrainConfig(
            seed=plan["smoke_seed"],
            total_timesteps=plan["smoke_steps"],
            eval_freq=64,
            learning_starts=32,
            batch_size=8,
            buffer_size=512,
            hidden_sizes=(16,),
        )
        summary = paired_run(
            config, validation[:4], [0, 64, 128, 256], args.root / "smoke", limits=limits
        )
        if summary["C_optimizer_updates"] == 0 or summary["D_optimizer_updates"] != 0:
            raise AssertionError("Smoke did not exercise learning and its frozen control")
        write_json(
            args.root / "smoke-gate.json",
            {"passed": True, "plan_sha256": plan_hash, "runtime": provenance()},
        )
    elif args.stage == "train":
        gate = read(args.root / "smoke-gate.json")
        if (
            not gate["passed"]
            or gate["plan_sha256"] != plan_hash
            or gate["runtime"] != provenance()
        ):
            raise ValueError("A successful smoke with matching plan and code is required")
        for seed in plan["training_seeds"]:
            config = TrainConfig(seed=seed, total_timesteps=50000)
            paired_run(
                config, validation, plan["checkpoints"], args.root / f"seed-{seed}", limits=limits
            )
    else:
        # Creating this directory is the once-only final gate; partial failures remain visible.
        destination = args.root / "final"
        destination.mkdir(exist_ok=False)
        registration = read(args.root / "preregistered.json")
        if registration["plan_sha256"] != plan_hash or registration["runtime"] != provenance():
            raise ValueError("Final evaluation requires the frozen preregistered protocol")
        selections = {}
        for seed in plan["training_seeds"]:
            folder = args.root / f"seed-{seed}"
            summary = read(folder / "summary.json")
            if summary["steps_per_arm"] != 50000 or summary["D_optimizer_updates"] != 0:
                raise ValueError("Incomplete paired study")
            paths = {
                "B": folder / "C-000000000.pt",
                "C_fixed": folder / "C-000050000.pt",
                "D": folder / "D-000050000.pt",
                "C_selected": folder / f"C-{summary['validation_selected_step']:09d}.pt",
            }
            selections[str(seed)] = {
                role: {
                    "path": path.as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for role, path in paths.items()
            }
        seeds = list(range(plan["final_start"], plan["final_start"] + plan["final_games"]))
        write_json(
            destination / "sealed-selection.json",
            {
                "models": selections,
                "seeds": seeds,
                "plan_sha256": plan_hash,
                "runtime": provenance(),
            },
        )
        config = TrainConfig(seed=plan["training_seeds"][0], total_timesteps=50000)
        a = rollout(None, config, seeds, mode="legal_random")
        a["metrics"] = episode_metrics(a)
        write_json(destination / "A.json", a)
        for seed, records in selections.items():
            cached = {}
            for role, record in records.items():
                if record["path"] not in cached:
                    model, _ = load_verified(Path(record["path"]))
                    result = rollout(model, config, seeds, mode="masked")
                    result["metrics"] = episode_metrics(result)
                    cached[record["path"]] = result
                write_json(destination / f"{seed}-{role}.json", cached[record["path"]])
            print(f"Final seed={seed} completed", flush=True)
        write_json(
            destination / "completed.json", {"status": "complete", "models": len(selections)}
        )


if __name__ == "__main__":
    main()
