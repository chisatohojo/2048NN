"""Register immutable conditions, verify exact resume, then extend five models to 100k."""

import argparse
import json
from pathlib import Path

import numba

from learning_2048_phase3a.experiment import smoke, train
from learning_2048_phase3a.protocol import register, validate_plan, verify_registration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "smoke", "train"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase3a"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase3a-plan.json"))
    args = parser.parse_args()
    plan = validate_plan(json.loads(args.plan.read_text()))
    numba.set_num_threads(1)
    if args.stage == "register":
        register(args.root, plan, args.plan)
        return
    registration = verify_registration(args.root, plan, args.plan)
    if args.stage == "smoke":
        smoke(args.root, plan, registration)
    else:
        train(args.root, plan, registration)


if __name__ == "__main__":
    main()
