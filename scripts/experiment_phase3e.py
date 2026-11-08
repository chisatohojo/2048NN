"""Register fixed inference-only factors, then evaluate immutable saved policies."""

import argparse
import json
from pathlib import Path

import numba

from learning_2048_phase3e.experiment import register, run, validate, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "run"))
    p.add_argument("--root", type=Path, default=Path("runs/phase3e"))
    args = p.parse_args()
    plan = validate(json.loads(Path("configs/phase3e-plan.json").read_text()))
    numba.set_num_threads(1)
    if args.stage == "register":
        register(args.root, plan)
    else:
        run(args.root, plan, verify(args.root, plan))


if __name__ == "__main__":
    main()
