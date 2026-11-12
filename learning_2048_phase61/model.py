"""Versioned dense tables and deterministic migration from saturated phase 6 weights."""

import hashlib
import json
from pathlib import Path

import numpy as np

from learning_2048_phase6.model import load_checkpoint as load_v1
from learning_2048_phase14.mechanics import PATTERNS
from learning_2048_phase61 import kernel

OLD_RADIX = 12
RADIX = 16


def migrate(weights):
    if weights.shape != (17, OLD_RADIX**4) or weights.dtype != np.float32:
        raise ValueError("Expected phase 6 radix-12 weights")
    if not np.isfinite(weights).all():
        raise ValueError("Invalid source weights")
    indices = np.arange(RADIX**4, dtype=np.int64)
    mapping = np.zeros_like(indices)
    for digit in range(4):
        rank = (indices // (RADIX**digit)) % RADIX
        mapping += np.minimum(rank, OLD_RADIX - 1) * (OLD_RADIX**digit)
    return np.ascontiguousarray(weights[:, mapping])


def migrate_checkpoint(path):
    weights, info = load_v1(path)
    source = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return migrate(weights), {
        "migration_source_sha256": source,
        "migration_source_weight_sha256": info["weight_sha256"],
        "migration": "radix16_each_digit_min11_v1",
    }


def rollout(weights, seed, *, goal=8192, max_steps=4000, learning=False, alpha=0.1):
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid seed")
    if goal is not None and (type(goal) is not int or goal < 2048 or goal & (goal - 1)):
        raise ValueError("Invalid goal")
    if type(max_steps) is not int or not 1 <= max_steps <= 4000:
        raise ValueError("Invalid step cap")
    if weights.shape != (17, RADIX**4) or weights.dtype != np.float32:
        raise ValueError("Invalid V2 weights")
    if not np.isfinite(alpha) or not 0 < alpha <= 0.1:
        raise ValueError("Invalid alpha")
    if learning and not weights.flags.writeable:
        raise ValueError("Training needs writable weights")
    if not learning and not weights.flags.writeable:
        weights = weights.copy()
    chance = np.random.default_rng(seed).random((max_steps + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(max_steps)
    r = kernel.play(
        weights, chance, ties, 0 if goal is None else goal.bit_length() - 1, 0, learning, alpha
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
    ) = r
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
    if weights.shape != (17, RADIX**4) or weights.dtype != np.float32:
        raise ValueError("Invalid V2 weights")
    if not np.isfinite(weights).all() or np.max(np.abs(weights)) > 1e7:
        raise FloatingPointError("Nonfinite or extreme weights")
    info = {
        **metadata,
        "schema": "phase61-feature-v2",
        "radix": RADIX,
        "feature_cap": 15,
        "patterns": PATTERNS.tolist(),
        "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
    }
    path = Path(path)
    with path.open("xb") as stream:
        np.savez_compressed(stream, weights=weights, metadata=json.dumps(info, sort_keys=True))
    restored, loaded = load_checkpoint(path)
    if loaded != info or not np.array_equal(restored, weights):
        raise ValueError("V2 checkpoint round-trip failed")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["metadata"]))
        weights = np.array(data["weights"], copy=True)
    if (
        info.get("schema") != "phase61-feature-v2"
        or info.get("radix") != RADIX
        or info.get("feature_cap") != 15
        or info.get("patterns") != PATTERNS.tolist()
        or weights.shape != (17, RADIX**4)
        or weights.dtype != np.float32
        or not np.isfinite(weights).all()
        or np.max(np.abs(weights)) > 1e7
        or hashlib.sha256(weights.tobytes()).hexdigest() != info.get("weight_sha256")
    ):
        raise ValueError("Invalid V2 checkpoint")
    return weights, info
