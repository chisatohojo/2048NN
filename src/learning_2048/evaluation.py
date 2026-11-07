"""Fixed-seed evaluation, separated from game mechanics and agent policy."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import gymnasium as gym

from learning_2048.agents import Agent, RandomAgent
from learning_2048.env import Game2048Env


def evaluate(
    seeds: Sequence[int],
    *,
    agent_seed_offset: int = 1_000_000,
    max_steps: int = 100_000,
    agent_factory: Callable[[int], Agent] = RandomAgent,
) -> dict[str, Any]:
    """Run each seed independently. TimeLimit counts ineffective actions too."""
    if not seeds or max_steps < 1 or any(seed < 0 for seed in seeds):
        raise ValueError("Use nonempty nonnegative seeds and positive max_steps")
    if any(seed + agent_seed_offset < 0 for seed in seeds):
        raise ValueError("Agent seeds must be nonnegative")
    episodes = []
    started = perf_counter()
    for seed in seeds:
        env = gym.wrappers.TimeLimit(Game2048Env(), max_episode_steps=max_steps)
        agent_seed = seed + agent_seed_offset
        agent = agent_factory(agent_seed)
        episode_start = perf_counter()
        try:
            observation, info = env.reset(seed=seed)
            steps = 0
            invalid_moves = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.act(observation, info)
                observation, _, terminated, truncated, info = env.step(action)
                steps += 1
                invalid_moves += not info["moved"]
            episodes.append(
                {
                    "seed": seed,
                    "agent_seed": agent_seed,
                    "score": info["score"],
                    "max_tile": info["max_tile"],
                    "won": info["won"],
                    "steps": steps,
                    "invalid_moves": invalid_moves,
                    "terminated": terminated,
                    "truncated": truncated,
                    "elapsed_seconds": perf_counter() - episode_start,
                }
            )
        finally:
            env.close()
    elapsed = perf_counter() - started
    count = len(episodes)
    return {
        "schema_version": 1,
        "config": {
            "agent": agent_factory.__name__,
            "environment": "Learning2048-v0",
            "terminate_on_win": True,
            "seeds": list(seeds),
            "agent_seed_offset": agent_seed_offset,
            "max_steps": max_steps,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": version("numpy"),
            "gymnasium": version("gymnasium"),
            "source_sha256": {
                path.relative_to(Path(__file__).parent).as_posix(): hashlib.sha256(
                    path.read_text(encoding="utf-8").encode("utf-8")
                ).hexdigest()
                for path in sorted(Path(__file__).parent.rglob("*.py"))
            },
        },
        "summary": {
            "games": count,
            "mean_score": sum(e["score"] for e in episodes) / count,
            "max_score": max(e["score"] for e in episodes),
            "max_tile": max(e["max_tile"] for e in episodes),
            "mean_max_tile": sum(e["max_tile"] for e in episodes) / count,
            "max_tile_histogram": {
                str(tile): count
                for tile, count in sorted(Counter(e["max_tile"] for e in episodes).items())
            },
            "achievement_2048_rate": sum(e["won"] for e in episodes) / count,
            "truncated_games": sum(e["truncated"] for e in episodes),
            "total_steps": sum(e["steps"] for e in episodes),
            "elapsed_seconds": elapsed,
            "steps_per_second": sum(e["steps"] for e in episodes) / elapsed,
        },
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--agent-seed-offset", type=int, default=1_000_000)
    parser.add_argument("--max-steps", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("runs/random-baseline.json"))
    args = parser.parse_args()
    if args.games < 1 or args.seed_start < 0 or args.max_steps < 1:
        parser.error("games/max-steps must be positive; seed-start must be nonnegative")
    if args.seed_start + args.agent_seed_offset < 0:
        parser.error("agent seeds must be nonnegative")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new path")
    result = evaluate(
        list(range(args.seed_start, args.seed_start + args.games)),
        agent_seed_offset=args.agent_seed_offset,
        max_steps=args.max_steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
