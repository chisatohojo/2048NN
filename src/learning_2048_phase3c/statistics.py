"""Two prespecified contrasts; Bonferroni intervals retain learning-seed units."""

import math

import numpy as np


def critical(df, p=0.9875):
    if df not in (4, 9):
        raise ValueError("Five- and ten-seed analyses only")

    def integral(theta):
        power = df - 1
        initial = power % 2
        value = theta if initial == 0 else math.sin(theta)
        for k in range(initial + 2, power + 1, 2):
            value = math.sin(theta) * math.cos(theta) ** (k - 1) / k + (k - 1) / k * value
        return value

    normalization = integral(math.pi / 2)
    lo, hi = 0.0, 100.0
    for _ in range(80):
        middle = (lo + hi) / 2
        if 0.5 + 0.5 * integral(math.atan(middle / math.sqrt(df))) / normalization < p:
            lo = middle
        else:
            hi = middle
    return (lo + hi) / 2


def contrast(after, before, *, resamples=10000, seed=20261113):
    a, b = np.asarray(after, float), np.asarray(before, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] not in (5, 10):
        raise ValueError("Paired five/ten learning-seed matrices required")
    if a.shape[1] != 200 or not np.isfinite(a - b).all():
        raise ValueError("The common 200 validation games are required")
    diff = a - b
    means = diff.mean(1)
    n = len(means)
    se = means.std(ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, resamples, 128):
        count = min(128, resamples - start)
        rows = rng.integers(n, size=(count, n))
        cols = rng.integers(200, size=(count, 200))
        samples.extend(diff[rows[:, :, None], cols[:, None, :]].mean((1, 2)).tolist())
    intervals = {}
    for name, p, tail in (("nominal95", 0.975, 0.025), ("bonferroni97_5", 0.9875, 0.0125)):
        half = critical(n - 1, p) * se
        intervals[name] = {
            "seed_t": [float(means.mean() - half), float(means.mean() + half)],
            "crossed_bootstrap": np.quantile(samples, [tail, 1 - tail]).tolist(),
        }
    return {
        "mean_difference": float(means.mean()),
        "learning_seed_means": means.tolist(),
        "learning_seed_sample_std": float(means.std(ddof=1)),
        "independent_units": n,
        "degrees_of_freedom": n - 1,
        "positive_seeds": int((means > 0).sum()),
        "negative_seeds": int((means < 0).sum()),
        "intervals": intervals,
        "paired_differences": diff.tolist(),
        "resamples": resamples,
        "analysis_seed": seed,
    }


def verdict(result):
    ci = result["intervals"]["bonferroni97_5"]
    if ci["seed_t"][0] > 0 and ci["crossed_bootstrap"][0] > 0 and result["positive_seeds"] >= 8:
        return "A"
    return "C" if result["mean_difference"] > 0 else "B"
