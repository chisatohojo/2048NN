"""Frozen diagnosis, technical gates, fixed 10-seed learning, and legacy baseline."""

import argparse
import json
from pathlib import Path

import numba

from learning_2048_phase3d.experiment import baseline, prediagnosis, smoke, train
from learning_2048_phase3d.protocol import register, validate, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("register", "diagnose", "smoke", "first", "remaining", "baseline")
    )
    p.add_argument("--root", type=Path, default=Path("runs/phase3d-main"))
    args = p.parse_args()
    plan = validate(json.loads(Path("configs/phase3d-plan.json").read_text()))
    numba.set_num_threads(1)
    if args.stage == "register":
        register(args.root, plan)
    else:
        verify(args.root, plan)
        if args.stage == "diagnose":
            prediagnosis(args.root, plan)
        elif args.stage == "smoke":
            smoke(args.root, plan)
        elif args.stage == "baseline":
            baseline(args.root, plan)
        else:
            train(args.root, plan, remaining=args.stage == "remaining")


if __name__ == "__main__":
    main()
