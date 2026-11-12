"""Standalone CPU-only student inference; no teacher weights are needed."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from learning_2048_phase66.kernel import student_game


def load_model(path):
    """Read the numeric student checkpoint without importing the training library."""
    with np.load(path, allow_pickle=False) as data:
        params = tuple(data[f"p{i}"].copy() for i in range(6))
        metadata = json.loads(str(data["metadata"]))
    shapes = ((64, 21), (64,), (32, 64), (32,), (4, 32), (4,))
    if any(
        x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all()
        for x, shape in zip(params, shapes, strict=True)
    ):
        raise ValueError("Invalid student checkpoint")
    return params, metadata


def rollout(params, seed, max_steps=4000):
    if (
        type(seed) is not int
        or seed < 0
        or type(max_steps) is not int
        or not 1 <= max_steps <= 8000
    ):
        raise ValueError("Invalid seed or step limit")
    chance = np.random.default_rng(seed).random((max_steps + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(max_steps)
    # The teacher argument is never accessed with check_teacher=False.
    empty_teacher = np.empty((0, 0), dtype=np.float32)
    start = time.perf_counter()
    result = student_game(empty_teacher, params, chance, ties, False)
    return {
        "seed": seed,
        "score": int(result[0]),
        "max_tile": 1 << int(result[1]),
        "steps": int(result[2]),
        "game_over": bool(result[3]),
        "truncated": bool(result[4]),
        "first2048": int(result[5]),
        "first4096": int(result[6]),
        "first8192": int(result[7]),
        "seconds": time.perf_counter() - start,
        "actions": result[9].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--max-steps", type=int, default=4000)
    args = parser.parse_args()
    params, metadata = load_model(args.model)
    print(json.dumps({"model": metadata, "game": rollout(params, args.seed, args.max_steps)}))


if __name__ == "__main__":
    main()
