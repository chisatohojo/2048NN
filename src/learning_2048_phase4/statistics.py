"""Two specified contrasts, ten paired learning seeds and 1000 shared games."""

import numpy as np

from learning_2048_phase3c.statistics import critical


def contrast(differences, *, resamples=10000, seed=20261119):
    d = np.asarray(differences, float)
    if d.shape != (10, 1000) or not np.isfinite(d).all() or resamples < 100:
        raise ValueError("Expected ten paired model seeds by 1000 game seeds")
    row = d.mean(1)
    se = row.std(ddof=1) / np.sqrt(10)
    rng = np.random.default_rng(seed)
    game = []
    cross = []
    for start in range(0, resamples, 64):
        n = min(64, resamples - start)
        rows = rng.integers(10, size=(n, 10))
        cols = rng.integers(1000, size=(n, 1000))
        cross.extend(d[rows[:, :, None], cols[:, None, :]].mean((1, 2)).tolist())
        game.extend(d.mean(0)[cols].mean(1).tolist())
    result = {}
    for label, tail in (("nominal95", 0.025), ("bonferroni97_5", 0.0125)):
        h = critical(9, 1 - tail) * se
        result[label] = {
            "seed_t": [float(row.mean() - h), float(row.mean() + h)],
            "game_only_bootstrap": np.quantile(game, [tail, 1 - tail]).tolist(),
            "crossed_bootstrap": np.quantile(cross, [tail, 1 - tail]).tolist(),
        }
    return {
        "mean_difference": float(row.mean()),
        "learning_seed_means": row.tolist(),
        "learning_seed_sample_std": float(row.std(ddof=1)),
        "positive_seeds": int((row > 0).sum()),
        "negative_seeds": int((row < 0).sum()),
        "intervals": result,
        "paired_differences": d.tolist(),
        "resamples": resamples,
        "analysis_seed": seed,
        "independent_learning_pairs": 10,
    }
