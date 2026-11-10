"""Register, smoke-test, train and evaluate the fixed Phase 3F protocol."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from learning_2048_phase3f.experiment import register, run, train_seed, verify

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("register", "smoke", "run", "verify"))
    p.add_argument("--root", type=Path, default=Path("runs/phase3f-main"))
    args = p.parse_args()
    if args.command == "register":
        register(args.root)
    elif args.command == "smoke":
        verify(args.root)
        train_seed(args.root, 2400000000, target=50)
        train_seed(args.root, 2400000000, target=100, resume=50)
        verify(args.root)
    elif args.command == "verify":
        verify(args.root)
        print("Frozen protocol, old artifacts and teachers unchanged")
    else:
        run(args.root)
