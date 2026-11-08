"""Single-seed resume gate, five-seed staged training and fixed reference policies."""

import argparse
import json
from pathlib import Path

import numba

from learning_2048_phase14.experiment import references, smoke, train_seed
from learning_2048_phase14.protocol import provenance, sha, validate_plan, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "references"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase14"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase14-plan.json"))
    parser.add_argument("--until", type=int, choices=(10000, 50000), default=10000)
    args = parser.parse_args()
    plan = validate_plan(json.loads(args.plan.read_text()))
    numba.set_num_threads(1)
    args.root.mkdir(parents=True, exist_ok=True)
    registration = {"plan": plan, "plan_sha256": sha(args.plan), "runtime": provenance()}
    if args.stage == "smoke":
        write_json(args.root / "preregistered.json", registration)
        smoke(args.root, plan)
        return
    if json.loads((args.root / "preregistered.json").read_text()) != registration:
        raise ValueError("Protocol/source changed since registration")
    gate = json.loads((args.root / "smoke-gate.json").read_text())
    if not gate["passed"] or gate["runtime"] != provenance():
        raise ValueError("Matching successful smoke and resume gate required")
    if args.stage == "references":
        references(args.root, plan)
    else:
        if args.until == 50000:
            # All seeds must finish 10k before anyone is extended; no score-based gate.
            for seed in plan["training_seeds"]:
                folder = args.root / f"seed-{seed}"
                if not (folder / "segment-000000-010000.json").exists():
                    raise ValueError("Complete the 10k stage in all seeds before extension")
        for seed in plan["training_seeds"]:
            train_seed(args.root, plan, seed, args.until)


if __name__ == "__main__":
    main()
