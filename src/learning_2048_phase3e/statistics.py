"""Four paired factorial contrasts; four-comparison Bonferroni sensitivity."""

import numpy as np

from learning_2048_phase3c.statistics import critical


def summarize(differences, *, resamples=10000, seed=20261115):
    d = np.asarray(differences, float)
    if d.shape != (10, 500) or not np.isfinite(d).all() or resamples < 100:
        raise ValueError("Ten paired learning seeds by 500 shared game seeds required")
    means = d.mean(1)
    se = means.std(ddof=1) / np.sqrt(10)
    rng = np.random.default_rng(seed)
    cross, game = [], []
    for start in range(0, resamples, 128):
        n = min(128, resamples - start)
        rows = rng.integers(10, size=(n, 10))
        cols = rng.integers(500, size=(n, 500))
        cross.extend(d[rows[:, :, None], cols[:, None, :]].mean((1, 2)).tolist())
        game.extend(d.mean(0)[cols].mean(1).tolist())
    intervals = {}
    for name, tail in (("nominal95", 0.025), ("bonferroni98_75", 0.00625)):
        half = critical(9, 1 - tail) * se
        intervals[name] = {
            "seed_t": [float(means.mean() - half), float(means.mean() + half)],
            "game_only_bootstrap": np.quantile(game, [tail, 1 - tail]).tolist(),
            "crossed_bootstrap": np.quantile(cross, [tail, 1 - tail]).tolist(),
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


def differences(matrices, coefficients):
    order = ("A0", "A1", "B0", "B1")
    arrays = [np.asarray(matrices[c], float) for c in order]
    if any(a.shape != (10, 500) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Four aligned ten-by-500 matrices required")
    return {
        name: sum((k * a for k, a in zip(coeff, arrays, strict=True)), np.zeros((10, 500)))
        for name, coeff in coefficients.items()
    }
