"""Extended checkpoint validation only; episodes and updates remain Phase 1.4 methods."""

import json
from pathlib import Path

import numpy as np

from learning_2048_phase14.mechanics import PATTERNS, RADIX
from learning_2048_phase14.model import Config, NTuple
from learning_2048_phase14.protocol import sha


def load_extended(path: Path):
    """Schema 1 tables with a Phase 3A sidecar, capped at 100k instead of legacy 50k."""
    sidecar = path.with_name(path.name.replace("game-", "checkpoint-")).with_suffix(".json")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if record.get("format") != "phase3a-extension-v1" or sha(path) != record["model_sha256"]:
        raise ValueError("Extended checkpoint format/checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(str(archive["metadata"]))
        config = Config(**info["config"])
        expected = {
            "schema": 1,
            "config": info["config"],
            "games": info["games"],
            "steps": info["steps"],
            "updates": info["updates"],
            "radix": RADIX,
            "patterns": PATTERNS.tolist(),
            "dtype": "float32",
            "gamma": 1.0,
            "tie_rule": "uniform_exact_max_pcg64_seed_plus_2pow40",
            "resume": "episode_boundary_seed_plus_games; no hidden RNG",
        }
        if info != expected:
            raise ValueError("N-tuple representation/update metadata changed")
        if any(type(info[k]) is not int or info[k] < 0 for k in ("games", "steps", "updates")):
            raise ValueError("Invalid progress counters")
        if (
            info["games"] > 100000
            or info["steps"] != info["updates"]
            or not info["games"] <= info["steps"] <= info["games"] * config.max_steps
        ):
            raise ValueError("Invalid extended resume progress")
        if any(info[k] != record[k] for k in ("games", "steps", "updates")):
            raise ValueError("Sidecar progress mismatch")
        model = NTuple(config)
        weights = archive["weights"]
        if (
            weights.dtype != np.float32
            or weights.shape != model.weights.shape
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Invalid table weights")
        model.weights[:] = weights
        model.games, model.steps, model.updates = info["games"], info["steps"], info["updates"]
    return model
