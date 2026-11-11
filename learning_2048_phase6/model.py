"""Safe continuation rollouts and episode-boundary checkpoints."""

import hashlib
import json
from pathlib import Path

import numpy as np

from learning_2048_phase6 import kernel
from learning_2048_phase14.mechanics import PATTERNS, RADIX


def rollout(weights, seed, *, goal=8192, max_steps=4000, bonus4096=0, learning=False, alpha=0.1):
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid game seed")
    if goal is not None and (type(goal) is not int or goal < 2048 or goal & (goal - 1)):
        raise ValueError("Invalid goal")
    if type(max_steps) is not int or not 1 <= max_steps <= 4000:
        raise ValueError("Invalid step cap")
    if bonus4096 not in (0, 8192) or not np.isfinite(alpha) or not 0 < alpha <= 0.1:
        raise ValueError("Unsupported fixed research settings")
    if weights.shape != (len(PATTERNS), RADIX**4) or weights.dtype != np.float32:
        raise ValueError("Invalid weights")
    if learning and not weights.flags.writeable:
        raise ValueError("Training requires writable weights")
    if not learning and not weights.flags.writeable:
        # Numba types both branches of the kernel even when learning is false.
        weights = weights.copy()
    chance = np.random.default_rng(seed).random((max_steps + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(max_steps)
    result = kernel.play(
        weights,
        chance,
        ties,
        0 if goal is None else goal.bit_length() - 1,
        bonus4096,
        learning,
        alpha,
    )
    (
        score,
        maximum,
        steps,
        reached_goal,
        game_over,
        truncated,
        b2048,
        b4096,
        first2048,
        first4096,
        first8192,
        empty2048,
        empty4096,
        pos2048,
        pos4096,
        td_abs,
        actions,
    ) = result
    return {
        "seed": seed,
        "score": int(score),
        "max_tile": 1 << int(maximum),
        "steps": int(steps),
        "goal_reached": bool(reached_goal),
        "game_over": bool(game_over),
        "truncated": bool(truncated),
        "bonus2048": int(b2048),
        "bonus4096": int(b4096),
        "learning_reward": int(score + b2048 + b4096),
        "first2048": int(first2048),
        "first4096": int(first4096),
        "first8192": int(first8192),
        "empty2048": int(empty2048),
        "empty4096": int(empty4096),
        "position2048": int(pos2048),
        "position4096": int(pos4096),
        "td_abs_sum": float(td_abs),
        "actions": actions.tolist(),
    }


def save_checkpoint(path, weights, metadata):
    path = Path(path)
    if not np.isfinite(weights).all() or np.max(np.abs(weights)) > 1e7:
        raise FloatingPointError("Invalid weight checkpoint")
    metadata = {
        **metadata,
        "schema": "phase6-continuation-v1",
        "radix": RADIX,
        "patterns": PATTERNS.tolist(),
        "feature_cap": 11,
        "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
    }
    with path.open("xb") as stream:
        np.savez_compressed(stream, weights=weights, metadata=json.dumps(metadata, sort_keys=True))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    restored, info = load_checkpoint(path)
    if info != metadata or not np.array_equal(restored, weights):
        raise ValueError("Checkpoint round-trip failed")
    return digest


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        weights = np.array(data["weights"], copy=True)
    if (
        metadata.get("schema") != "phase6-continuation-v1"
        or metadata.get("radix") != RADIX
        or metadata.get("patterns") != PATTERNS.tolist()
        or metadata.get("feature_cap") != 11
        or weights.shape != (len(PATTERNS), RADIX**4)
        or weights.dtype != np.float32
        or not np.isfinite(weights).all()
        or np.max(np.abs(weights)) > 1e7
        or hashlib.sha256(weights.tobytes()).hexdigest() != metadata.get("weight_sha256")
    ):
        raise ValueError("Invalid continuation checkpoint")
    return weights, metadata
