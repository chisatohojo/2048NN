"""One paired 50k contrast; learning seeds and shared game seeds stay distinct."""

import numpy as np

from learning_2048_phase3b.statistics import metrics as basic_metrics
from learning_2048_phase3c.statistics import critical


def metrics(episodes):
    result = basic_metrics(episodes)
    wins = [e for e in episodes if e["won"]]
    reached = [e for e in episodes if e["first_1024_step"] is not None]
    opp = sum(e["win_opportunity_steps"] for e in episodes)
    declined = sum(e["declined_win_steps"] for e in episodes)
    steps = sum(e["length"] for e in episodes)
    result.update(
        {
            "win_games": len(wins),
            "reached_1024_games": len(reached),
            "win_rate_given_1024": len(wins) / len(reached) if reached else None,
            "mean_win_steps": float(np.mean([e["length"] for e in wins])) if wins else None,
            "median_win_steps": float(np.median([e["length"] for e in wins])) if wins else None,
            "mean_win_score": float(np.mean([e["score"] for e in wins])) if wins else None,
            "median_win_score": float(np.median([e["score"] for e in wins])) if wins else None,
            "mean_steps_after_1024": float(
                np.mean([e["length"] - e["first_1024_step"] for e in reached])
            )
            if reached
            else None,
            "win_opportunity_steps": opp,
            "declined_win_steps": declined,
            "decline_rate_given_opportunity": declined / opp if opp else None,
            "games_with_decline": sum(e["declined_win_steps"] > 0 for e in episodes),
            "failed_after_decline": sum(
                e["declined_win_steps"] > 0 and not e["won"] for e in episodes
            ),
            "strict_declines": sum(e["strict_declines"] for e in episodes),
            "max_decline_q_gap": max(e["max_decline_q_gap"] for e in episodes),
            "mean_merge_reward_per_step": sum(e["score"] for e in episodes) / steps,
            "max_merge_reward": max(e["max_merge_reward"] for e in episodes),
            "mean_abs_afterstate_value": sum(e["sum_abs_afterstate_value"] for e in episodes)
            / steps,
            "max_abs_afterstate_value": max(e["max_abs_afterstate_value"] for e in episodes),
            "max_abs_selected_q": max(e["max_abs_selected_q"] for e in episodes),
            "mean_learning_reward": float(np.mean([e["learning_reward"] for e in episodes])),
            "bonus_reward_sum": sum(e["bonus_reward"] for e in episodes),
            "bonus_events": sum(e["bonus_events"] for e in episodes),
        }
    )
    return result


def contrast(after, before, *, resamples=10000, seed=20261114):
    a, b = np.asarray(after, float), np.asarray(before, float)
    if a.shape != (10, 500) or b.shape != a.shape or not np.isfinite(a - b).all():
        raise ValueError("Ten learning seeds by the same 500 validation games required")
    d = a - b
    row = d.mean(1)
    half = critical(9, 0.975) * row.std(ddof=1) / np.sqrt(10)
    rng = np.random.default_rng(seed)
    crossed, game_only = [], []
    for start in range(0, resamples, 128):
        n = min(128, resamples - start)
        rows = rng.integers(10, size=(n, 10))
        columns = rng.integers(500, size=(n, 500))
        crossed.extend(d[rows[:, :, None], columns[:, None, :]].mean((1, 2)).tolist())
        game_only.extend(d.mean(0)[columns].mean(1).tolist())
    return {
        "mean_difference": float(row.mean()),
        "learning_seed_means": row.tolist(),
        "learning_seed_sample_std": float(row.std(ddof=1)),
        "independent_learning_seeds": 10,
        "degrees_of_freedom": 9,
        "positive_seeds": int((row > 0).sum()),
        "negative_seeds": int((row < 0).sum()),
        "seed_t_ci95": [float(row.mean() - half), float(row.mean() + half)],
        "crossed_bootstrap_ci95": np.quantile(crossed, [0.025, 0.975]).tolist(),
        "game_only_bootstrap_ci95": np.quantile(game_only, [0.025, 0.975]).tolist(),
        "paired_differences": d.tolist(),
        "analysis_seed": seed,
        "resamples": resamples,
    }


def verdict(result):
    a, b = result["seed_t_ci95"], result["crossed_bootstrap_ci95"]
    return {
        "positive_supported": a[0] > 0 and b[0] > 0,
        "practical_5pp_supported": a[0] >= 0.05 and b[0] >= 0.05,
        "practical_5pp_excluded": a[1] < 0.05 and b[1] < 0.05,
    }
