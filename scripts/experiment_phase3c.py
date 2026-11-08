"""Fixed registration, resource smoke, five-seed pilot and remaining-five learning."""

import argparse
import json
from pathlib import Path

import numba

from learning_2048_phase3c.experiment import smoke, train
from learning_2048_phase3c.protocol import register, validate, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "smoke", "pilot", "remaining"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase3c"))
    args = parser.parse_args()
    plan = validate(json.loads(Path("configs/phase3c-plan.json").read_text()))
    numba.set_num_threads(1)
    if args.stage == "register":
        register(args.root, plan)
    else:
        verify(args.root, plan)
        if args.stage == "smoke":
            smoke(args.root, plan)
        else:
            train(args.root, plan, remaining=args.stage == "remaining")


if __name__ == "__main__":
    main()
