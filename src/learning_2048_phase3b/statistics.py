"""Learning-seed inference; common game seeds remain a separate uncertainty source."""

import math
from statistics import NormalDist

import numpy as np

from learning_2048_phase12.statistics import paired_scores
from learning_2048_phase13.protocol import t4_quantile


def t95_critical(df):
    if df == 4:
        return t4_quantile(0.975)
    if df != 9:
        raise ValueError("Only five- or ten-learning-seed designs are registered")

    def integral(theta):
        result = theta
        for power in (2, 4, 6, 8):
            result = (
                math.sin(theta) * math.cos(theta) ** (power - 1) / power
                + (power - 1) / power * result
            )
        return result

    normalizer = integral(math.pi / 2)
    lower, upper = 0.0, 100.0
    for _ in range(80):
        x = (lower + upper) / 2
        cdf = 0.5 + 0.5 * integral(math.atan(x / 3)) / normalizer
        if cdf < 0.975:
            lower = x
        else:
            upper = x
    return (lower + upper) / 2


def paired(after, before, *, resamples=10000, seed=20261112):
    a, b = np.asarray(after, dtype=float), np.asarray(before, dtype=float)
    if a.ndim != 2 or a.shape[0] not in (5, 10):
        raise ValueError("Rows must be five or ten independent learning seeds")
    result = paired_scores(a, b, resamples=resamples, seed=seed)
    result.pop("learning_seed_t_ci95_df4")
    means = np.asarray(result["learning_seed_means"])
    half = t95_critical(len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))
    result.update(
        {
            "seed_t_ci95": [float(means.mean() - half), float(means.mean() + half)],
            "learning_seed_count": len(means),
            "degrees_of_freedom": len(means) - 1,
            "positive_seed_count": int((means > 0).sum()),
            "negative_seed_count": int((means < 0).sum()),
        }
    )
    return result


def decision(result, threshold=0.05):
    seed = result["seed_t_ci95"]
    crossed = result["crossed_seed_game_bootstrap_ci95"]
    if seed[0] >= threshold and crossed[0] >= threshold:
        return "A"
    if seed[1] < threshold and crossed[1] < threshold:
        return "B"
    return "C"


def precision_estimate(differences, half_width=0.025):
    """Approximate planning only, using nonnegative two-way variance components."""
    data = np.asarray(differences, dtype=float)
    if (
        data.ndim != 2
        or min(data.shape) < 2
        or not np.isfinite(data).all()
        or not np.isfinite(half_width)
        or half_width <= 0
    ):
        raise ValueError("Finite crossed observations and positive precision required")
    n, g = data.shape
    row, col, mean = data.mean(1), data.mean(0), data.mean()
    residual = data - row[:, None] - col[None, :] + mean
    noise = float((residual**2).sum() / ((n - 1) * (g - 1)))
    seed_var = max(0.0, float(row.var(ddof=1)) - noise / g)
    game_var = max(0.0, float(col.var(ddof=1)) - noise / n)
    z = NormalDist().inv_cdf(0.975)
    target = (half_width / z) ** 2
    available = target - game_var / g
    required_seeds = (
        max(2, math.ceil((seed_var + noise / g) / available)) if available > 0 else None
    )
    available_games = target - seed_var / n
    required_games = (
        max(2, math.ceil((game_var + noise / n) / available_games)) if available_games > 0 else None
    )
    simple = max(2, math.ceil((z * row.std(ddof=1) / half_width) ** 2))
    return {
        "target_half_width": half_width,
        "learning_seed_variance": seed_var,
        "shared_game_variance": game_var,
        "residual_variance": noise,
        "normal_seed_only_total": simple,
        "total_seeds_at_current_game_count": required_seeds,
        "additional_seeds_at_current_game_count": None
        if required_seeds is None
        else max(0, required_seeds - n),
        "total_games_at_current_seed_count": required_games,
        "assumptions": "Exploratory two-way random-effects moment estimates; normal approximation; "
        "binary outcomes and truncated variance estimates; not a power guarantee. "
        "No proposed extra experiments are run.",
    }


def metrics(episodes):
    score = np.array([e["score"] for e in episodes], dtype=float)
    length = np.array([e["length"] for e in episodes], dtype=float)
    return {
        "games": len(episodes),
        "mean_score": float(score.mean()),
        "median_score": float(np.median(score)),
        "score_std": float(score.std(ddof=1)),
        "score_quantiles": dict(
            zip(
                ("p05", "p25", "p50", "p75", "p95"),
                np.quantile(score, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                strict=True,
            )
        ),
        "max_tile": max(e["max_tile"] for e in episodes),
        "reach_rates": {
            str(t): float(np.mean([e["max_tile"] >= t for e in episodes]))
            for t in (512, 1024, 2048)
        },
        "mean_length": float(length.mean()),
        "median_length": float(np.median(length)),
        "truncation_rate": float(np.mean([e["truncated"] for e in episodes])),
    }
