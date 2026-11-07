"""Independent deterministic validation/final inference; no optimizer updates."""

from time import perf_counter

from learning_2048.agents import RandomAgent
from learning_2048.training.config import FINAL_SEEDS, VALIDATION_SEEDS, TrainConfig
from learning_2048.training.runtime import isolated_rng
from learning_2048.training.wrappers import LearningWrapper


def evaluate_policy(model, config: TrainConfig, *, split: str = "validation"):
    if split not in ("validation", "final"):
        raise ValueError("Evaluation split must be validation or final")
    seeds = VALIDATION_SEEDS if split == "validation" else FINAL_SEEDS
    started = perf_counter()
    episodes = []
    with isolated_rng():
        env = LearningWrapper(config)
        try:
            for seed in seeds:
                obs, info = env.reset(seed=seed)
                random_agent = RandomAgent(seed + 1_000_000) if model is None else None
                while True:
                    if random_agent is not None:
                        action = random_agent.act(obs, info)
                    else:
                        action = int(model.predict(obs, deterministic=True)[0])
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        episodes.append(info["episode_metrics"])
                        break
        finally:
            env.close()
    return {
        "split": split,
        "policy": "random" if model is None else "dqn_greedy",
        "seeds": list(seeds),
        "config": config.to_dict(),
        "summary": {
            "games": len(episodes),
            "mean_score": sum(e["score"] for e in episodes) / len(episodes),
            "max_score": max(e["score"] for e in episodes),
            "max_tile": max(e["max_tile"] for e in episodes),
            "achievement_2048_rate": sum(e["won"] for e in episodes) / len(episodes),
            "mean_length": sum(e["length"] for e in episodes) / len(episodes),
            "mean_learning_return": sum(e["learning_return"] for e in episodes) / len(episodes),
            "truncated_games": sum(e["truncated"] for e in episodes),
            "elapsed_seconds": perf_counter() - started,
        },
        "episodes": episodes,
    }
