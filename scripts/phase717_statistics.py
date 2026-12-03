"""Separate common evaluation-seed uncertainty from six training pairs."""

import numpy as np

from scripts.phase75_analyze import paired_delta

T95_DF5 = 2.570581835636305


def contrast(plan, series):
    games = plan["evaluation_games"]
    if len(series) != 6 or any(len(a) != games or len(b) != games for a, b in series):
        raise ValueError("Expected six matching common-seed pairs")
    rng = np.random.default_rng(plan["bootstrap_seed"])
    indices = rng.integers(games, size=(plan["bootstrap_draws"], games))
    by_pair = [paired_delta(a, b, indices) for a, b in series]
    means = np.array([row["mean_difference"] for row in by_pair])
    point = float(means.mean())
    radius = float(T95_DF5 * means.std(ddof=1) / np.sqrt(len(means)))
    shared = np.mean([np.asarray(b, dtype=float) - a for a, b in series], axis=0)
    return {
        "by_pair": by_pair,
        "paired_shared_seed": paired_delta(np.zeros(games), shared, indices),
        "independent_six_pairs_t95": [point - radius, point + radius],
        "n_training_pairs": len(series),
    }
