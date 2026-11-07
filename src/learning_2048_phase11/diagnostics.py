"""Instrumented, independently seeded rollouts shared by all comparison policies."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from learning_2048.training.observation import decode_board
from learning_2048.training.runtime import append_json, isolated_rng
from learning_2048.training.wrappers import LearningWrapper
from learning_2048_phase11.legal import observation_mask

ACTION_NAMES = ("up", "right", "down", "left")


def distribution(values):
    array = np.asarray(values, dtype=float)
    if not array.size:
        return {"count": 0}
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p05": float(np.quantile(array, 0.05)),
        "p50": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
    }


class SB3Policy:
    def __init__(self, model):
        self.model = model

    def q_values(self, observation):
        with torch.no_grad():
            return self.model.q_net(torch.as_tensor(observation).unsqueeze(0)).numpy()[0]


def rollout(policy, config, seeds, *, mode="unmasked", trace_path: Path | None = None):
    if mode not in ("unmasked", "masked", "random", "legal_random") or not seeds:
        raise ValueError("Use a supported policy mode and nonempty seed list")
    if trace_path is not None and trace_path.exists():
        raise FileExistsError(trace_path)
    started = perf_counter()
    counts = np.zeros(4, dtype=int)
    episodes, q_all, q_legal, q_illegal, q_gaps, raw_rewards, rewards = [], [], [], [], [], [], []
    illegal_greedy = q_steps = same_repeats = 0
    with isolated_rng():
        env = LearningWrapper(config)
        try:
            for seed in seeds:
                observation, _ = env.reset(seed=int(seed))
                rng = np.random.default_rng(int(seed) + 1_000_000)
                previous = None
                episode_counts = np.zeros(4, dtype=int)
                streak = longest = repeats = 0
                while True:
                    mask = observation_mask(observation)
                    q = policy.q_values(observation) if policy is not None else None
                    if q is not None:
                        if np.shape(q) != (4,) or not np.isfinite(q).all():
                            raise ValueError("Expected four finite Q values")
                        q_all.extend(q.tolist())
                        q_legal.extend(q[mask].tolist())
                        q_illegal.extend(q[~mask].tolist())
                        illegal_greedy += not mask[int(np.argmax(q))]
                        q_steps += 1
                        if (~mask).any():
                            q_gaps.append(float(q[~mask].max() - q[mask].max()))
                    if mode in ("random", "legal_random"):
                        choices = np.flatnonzero(mask) if mode == "legal_random" else np.arange(4)
                        action = int(rng.choice(choices))
                    else:
                        action = (
                            int(np.argmax(np.where(mask, q, -np.inf)))
                            if mode == "masked"
                            else int(np.argmax(q))
                        )
                    counts[action] += 1
                    episode_counts[action] += 1
                    repeated = (
                        previous is not None
                        and previous[1] == action
                        and np.array_equal(previous[0], observation)
                    )
                    repeats += repeated
                    same_repeats += repeated
                    previous = observation.copy(), action
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    if bool(mask[action]) != bool(info["moved"]):
                        raise AssertionError("Availability disagrees with actual game movement")
                    streak = 0 if info["moved"] else streak + 1
                    longest = max(longest, streak)
                    rewards.append(reward)
                    raw_rewards.append(info["raw_reward"])
                    if trace_path is not None:
                        append_json(
                            trace_path,
                            {
                                "seed": int(seed),
                                "step": env.steps,
                                "board": decode_board(observation).tolist(),
                                "action": action,
                                "mask": mask.tolist(),
                                "q": q.tolist() if q is not None else None,
                                "moved": info["moved"],
                                "raw_reward": info["raw_reward"],
                                "learning_reward": reward,
                                "score": info["score"],
                                "max_tile": info["max_tile"],
                                "terminated": terminated,
                                "truncated": truncated,
                                "truncation_reason": info["truncation_reason"],
                            },
                        )
                    observation = next_obs
                    if terminated or truncated:
                        metrics = dict(info["episode_metrics"])
                        metrics.update(
                            {
                                "effective_moves": metrics["length"] - metrics["invalid_moves"],
                                "action_counts": dict(
                                    zip(ACTION_NAMES, episode_counts.tolist(), strict=True)
                                ),
                                "longest_invalid_streak": longest,
                                "same_board_same_action_repeats": repeats,
                            }
                        )
                        episodes.append(metrics)
                        break
        finally:
            env.close()
    steps = int(counts.sum())
    invalid = sum(e["invalid_moves"] for e in episodes)
    reasons = Counter(
        e["truncation_reason"] or ("win" if e["won"] else "game_over") for e in episodes
    )
    return {
        "mode": mode,
        "seeds": list(seeds),
        "episodes": episodes,
        "summary": {
            "games": len(episodes),
            "steps": steps,
            "invalid_moves": invalid,
            "invalid_fraction": invalid / steps,
            "action_counts": dict(zip(ACTION_NAMES, counts.tolist(), strict=True)),
            "action_fractions": dict(zip(ACTION_NAMES, (counts / steps).tolist(), strict=True)),
            "same_board_same_action_repeats": same_repeats,
            "mean_effective_moves": sum(e["effective_moves"] for e in episodes) / len(episodes),
            "end_reasons": dict(reasons),
            "truncation_rate": sum(e["truncated"] for e in episodes) / len(episodes),
            "mean_score": sum(e["score"] for e in episodes) / len(episodes),
            "max_score": max(e["score"] for e in episodes),
            "max_tile": max(e["max_tile"] for e in episodes),
            "achievement_2048_rate": sum(e["won"] for e in episodes) / len(episodes),
            "raw_reward": distribution(raw_rewards),
            "learning_reward": distribution(rewards),
            "learning_return": distribution([e["learning_return"] for e in episodes]),
            "q_all": distribution(q_all),
            "q_legal": distribution(q_legal),
            "q_illegal": distribution(q_illegal),
            "q_illegal_minus_legal_max": distribution(q_gaps),
            "unmasked_greedy_illegal_fraction": illegal_greedy / q_steps if q_steps else None,
            "elapsed_seconds": perf_counter() - started,
        },
    }
