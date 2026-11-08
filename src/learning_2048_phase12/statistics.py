"""Paired score summaries with distinct game-seed and training-seed uncertainty."""

import numpy as np

# NIST t interval, 95% two-sided, five independent learning seeds (df=4).
T_975_DF4 = 2.7764451051977987


def episode_metrics(result):
    episodes = result["episodes"]
    scores = np.array([e["score"] for e in episodes], dtype=float)
    lengths = np.array([e["length"] for e in episodes], dtype=float)
    return {
        "games": len(episodes),
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "score_std": float(scores.std(ddof=1)),
        "score_quantiles": dict(
            zip(
                ("p05", "p25", "p50", "p75", "p95"),
                np.quantile(scores, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                strict=True,
            )
        ),
        "max_tile": max(e["max_tile"] for e in episodes),
        "tile_reach_rates": {
            str(tile): sum(e["max_tile"] >= tile for e in episodes) / len(episodes)
            for tile in (128, 256, 512, 1024, 2048)
        },
        "invalid_fraction": result["summary"]["invalid_fraction"],
        "truncation_rate": result["summary"]["truncation_rate"],
        "mean_length": float(lengths.mean()),
        "median_length": float(np.median(lengths)),
    }


def paired_scores(after, before, *, resamples=10000, seed=20261108):
    """Rows are learning seeds, columns are the same game seeds in both arms."""
    a, b = np.asarray(after, dtype=float), np.asarray(before, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not a.size
        or a.shape[1] < 2
        or not np.isfinite(a - b).all()
    ):
        raise ValueError("Expected finite paired matrices of equal shape")
    if resamples < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    difference = a - b
    means = difference.mean(1)
    rng = np.random.default_rng(seed)
    per_seed = []
    for values in difference:
        samples = values[rng.integers(len(values), size=(resamples, len(values)))].mean(1)
        per_seed.append(
            {
                "mean_difference": float(values.mean()),
                "median_difference": float(np.median(values)),
                "game_difference_std": float(values.std(ddof=1)),
                "paired_game_bootstrap_ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
        )
    combined = []
    for start in range(0, resamples, 128):
        n = min(128, resamples - start)
        rows = rng.integers(difference.shape[0], size=(n, difference.shape[0]))
        columns = rng.integers(difference.shape[1], size=(n, difference.shape[1]))
        combined.extend(difference[rows[:, :, None], columns[:, None, :]].mean((1, 2)).tolist())
    training_std = float(means.std(ddof=1)) if len(means) > 1 else None
    interval = None
    if len(means) == 5:
        half_width = T_975_DF4 * training_std / np.sqrt(5)
        interval = [float(means.mean() - half_width), float(means.mean() + half_width)]
    return {
        "mean_difference": float(means.mean()),
        "learning_seed_means": means.tolist(),
        "learning_seed_sample_std": training_std,
        "learning_seed_t_ci95_df4": interval,
        "crossed_seed_game_bootstrap_ci95": np.quantile(combined, [0.025, 0.975]).tolist(),
        "per_learning_seed": per_seed,
        "paired_differences": difference.tolist(),
        "bootstrap_resamples": resamples,
        "analysis_seed": seed,
        "unit": "learning seed x shared game seed; paired before/after",
    }
