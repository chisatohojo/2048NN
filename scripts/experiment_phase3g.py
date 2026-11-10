"""Register, smoke, train, replay old experiences, and evaluate fixed Phase 3G."""

import argparse
import os
from pathlib import Path

os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from learning_2048_phase3g.experiment import evaluate, replay_p05, smoke, train
from learning_2048_phase3g.protocol import register, verify

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=("register", "verify", "smoke", "train", "replay", "evaluate")
    )
    p.add_argument("--root", type=Path, default=Path("runs/phase3g"))
    args = p.parse_args()
    if args.command == "register":
        register(args.root)
    elif args.command == "verify":
        verify(args.root)
        print("Frozen plan and protected old outcomes verified")
    elif args.command == "smoke":
        verify(args.root)
        print(smoke(args.root))
    elif args.command == "train":
        train(args.root)
    elif args.command == "replay":
        replay_p05(args.root)
    else:
        evaluate(args.root)
