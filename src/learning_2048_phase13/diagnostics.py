"""Diagnostic-only priorities and position/orientation probes, separate from learning."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np

from learning_2048.training.config import TrainConfig
from learning_2048.training.observation import encode_board
from learning_2048.training.runtime import write_json
from learning_2048_phase11.diagnostics import rollout
from learning_2048_phase11.legal import observation_mask
from learning_2048_phase13.model import StudyConfig, StudyDQN


class FixedPriority:
    def __init__(self, order):
        if sorted(order) != list(range(4)):
            raise ValueError("A priority must contain each direction exactly once")
        self.values = np.zeros(4, dtype=np.float32)
        for rank, action in enumerate(order):
            self.values[action] = 4 - rank

    def q_values(self, observation):
        return self.values.copy()


def greedy(policy, obs):
    return int(np.argmax(np.where(observation_mask(obs), policy.q_values(obs), -np.inf)))


def diagnose(plan, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    seeds = list(range(plan["diagnostic_seeds"][0], plan["diagnostic_seeds"][1] + 1))
    config = TrainConfig(seed=plan["training_seeds"][0], total_timesteps=100000)
    random_result = rollout(None, config, seeds, mode="legal_random")
    write_json(output / "legal-random.json", random_result)
    priorities = {}
    for order in permutations(range(4)):
        label = "".join(str(a) for a in order)
        result = rollout(FixedPriority(order), config, seeds, mode="masked")
        write_json(output / f"fixed-{label}.json", result)
        priorities[label] = result["summary"]
    networks = {}
    for seed in plan["training_seeds"]:
        model = StudyDQN(StudyConfig(TrainConfig(seed=seed, total_timesteps=100000), "baseline"))
        trace = output / f"nn-{seed}-steps.jsonl"
        result = rollout(model, config, seeds, mode="masked", trace_path=trace)
        write_json(output / f"nn-{seed}.json", result)
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        rng = np.random.default_rng(20261109)
        sampled = [rows[i] for i in rng.choice(len(rows), min(200, len(rows)), replace=False)]
        rotations = {str(k): [] for k in (1, 2, 3)}
        agreements = {order: [] for order in priorities}
        for row in sampled:
            board = np.array(row["board"], dtype=np.int64).reshape(4, 4)
            for turns in (1, 2, 3):
                rotated = encode_board(np.rot90(board, turns).reshape(16))
                rotations[str(turns)].append(greedy(model, rotated) == (row["action"] - turns) % 4)
            obs = encode_board(board.reshape(16))
            for order in agreements:
                agreements[order].append(
                    greedy(FixedPriority(tuple(map(int, order))), obs) == row["action"]
                )
        probes = []
        for cell in range(16):
            board = np.zeros(16, dtype=np.int64)
            board[cell] = 2
            obs = encode_board(board)
            probes.append(
                {"cell": cell, "action": greedy(model, obs), "q": model.q_values(obs).tolist()}
            )
        networks[str(seed)] = {
            "performance": result["summary"],
            "rotation_equivariance": {k: float(np.mean(v)) for k, v in rotations.items()},
            "position_probes": probes,
            "fixed_priority_agreement": {k: float(np.mean(v)) for k, v in agreements.items()},
        }
        print(f"diagnostic seed={seed} mean={result['summary']['mean_score']:.2f}", flush=True)
    summary = {
        "diagnostic_seeds": seeds,
        "legal_random": random_result["summary"],
        "all_24_fixed_priorities": priorities,
        "untrained_networks": networks,
        "scope": "Diagnostic only; priority policies are never used in training or model selection",
    }
    write_json(output / "summary.json", summary)
    return summary
