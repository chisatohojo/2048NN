"""Register, spend the first ten games on smoke, then finish exactly five new 100k runs."""

import argparse
import json
from pathlib import Path

import numba

from learning_2048_phase3b.experiment import smoke, train
from learning_2048_phase3b.protocol import register, validate, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "smoke", "train"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase3b"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase3b-plan.json"))
    args = parser.parse_args()
    plan = validate(json.loads(args.plan.read_text()))
    numba.set_num_threads(1)
    if args.stage == "register":
        register(args.root, plan, args.plan)
    else:
        verify(args.root, plan, args.plan)
        smoke(args.root, plan) if args.stage == "smoke" else train(args.root, plan)


if __name__ == "__main__":
    main()
