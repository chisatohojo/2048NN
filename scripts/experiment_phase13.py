"""Read-only diagnostics, short smoke, and a fixed three-condition five-seed study."""

import argparse
import hashlib
import json
from pathlib import Path

from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import configure_cpu, write_json
from learning_2048_phase13.diagnostics import diagnose
from learning_2048_phase13.experiment import run_group
from learning_2048_phase13.protocol import provenance, validate_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "smoke", "train"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase13"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase13-plan.json"))
    args = parser.parse_args()
    plan = validate_plan(json.loads(args.plan.read_text(encoding="utf-8")))
    args.root.mkdir(parents=True, exist_ok=True)
    configure_cpu(plan["threads"])
    plan_hash = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    validation = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    limits = {
        "memory_mib": plan["memory_mib"],
        "growth_mib": plan["growth_mib"],
        "seconds": plan["group_seconds"],
    }
    if args.stage == "diagnose":
        inventory = {
            p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for parent in (Path("runs"), Path("artifacts"))
            for p in sorted(parent.rglob("*"))
            if p.is_file() and not any(part.startswith("phase13") for part in p.parts)
        }
        write_json(args.root / "legacy-inventory.json", inventory)
        write_json(
            args.root / "preregistered.json",
            {"plan": plan, "plan_sha256": plan_hash, "runtime": provenance()},
        )
        diagnose(plan, args.root / "diagnostic")
    elif args.stage == "smoke":
        registration = json.loads((args.root / "preregistered.json").read_text())
        if registration["plan_sha256"] != plan_hash or registration["runtime"] != provenance():
            raise ValueError("Diagnostic protocol/source changed")
        config = TrainConfig(
            seed=plan["smoke_seed"],
            total_timesteps=256,
            eval_freq=64,
            learning_starts=32,
            buffer_size=512,
            batch_size=8,
            hidden_sizes=(16,),
        )
        result = run_group(
            config, validation[:4], [0, 64, 128, 256], args.root / "smoke", limits=limits
        )
        if any(v == 0 for v in result["updates"].values()):
            raise AssertionError("Smoke did not exercise all three optimizers")
        write_json(
            args.root / "smoke-gate.json",
            {"passed": True, "plan_sha256": plan_hash, "runtime": provenance()},
        )
    else:
        gate = json.loads((args.root / "smoke-gate.json").read_text())
        if (
            not gate["passed"]
            or gate["plan_sha256"] != plan_hash
            or gate["runtime"] != provenance()
        ):
            raise ValueError("Matching successful smoke is required")
        for seed in plan["training_seeds"]:
            config = TrainConfig(seed=seed, total_timesteps=100000)
            run_group(
                config, validation, plan["checkpoints"], args.root / f"seed-{seed}", limits=limits
            )


if __name__ == "__main__":
    main()
