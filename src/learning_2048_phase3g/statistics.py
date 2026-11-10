"""Prespecified eight paired contrasts; learning seed and game seed uncertainty separated."""

import numpy as np

from learning_2048_phase3c.statistics import critical


def summarize(differences, *, resamples=10000, seed=20261117):
    d = np.asarray(differences, float)
    if d.shape != (10, 500) or not np.isfinite(d).all() or resamples < 100:
        raise ValueError("Expected ten paired learning seeds by 500 shared game seeds")
    means = d.mean(1)
    se = means.std(ddof=1) / np.sqrt(10)
    rng = np.random.default_rng(seed)
    crossed, game_only = [], []
    for start in range(0, resamples, 128):
        n = min(128, resamples - start)
        rows = rng.integers(10, size=(n, 10))
        cols = rng.integers(500, size=(n, 500))
        crossed.extend(d[rows[:, :, None], cols[:, None, :]].mean((1, 2)).tolist())
        game_only.extend(d.mean(0)[cols].mean(1).tolist())
    intervals = {}
    for name, tail in (("nominal95", 0.025), ("bonferroni99_375", 0.003125)):
        half = critical(9, 1 - tail) * se
        intervals[name] = {
            "seed_t": [float(means.mean() - half), float(means.mean() + half)],
            "game_only_bootstrap": np.quantile(game_only, [tail, 1 - tail]).tolist(),
            "crossed_bootstrap": np.quantile(crossed, [tail, 1 - tail]).tolist(),
        }
    return {
        "mean_difference": float(means.mean()),
        "learning_seed_means": means.tolist(),
        "learning_seed_sample_std": float(means.std(ddof=1)),
        "independent_learning_seeds": 10,
        "degrees_of_freedom": 9,
        "positive_seeds": int((means > 0).sum()),
        "negative_seeds": int((means < 0).sum()),
        "intervals": intervals,
        "paired_differences": d.tolist(),
        "resamples": resamples,
        "analysis_seed": seed,
    }
