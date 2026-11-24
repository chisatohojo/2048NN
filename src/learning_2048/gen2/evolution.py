"""Generation barriers and independent PCG64 randomness for evolution."""

import base64
import math
from dataclasses import dataclass

import numpy as np

from .network import genome_hash, initialize, mutate, unpack


@dataclass(frozen=True, slots=True)
class Individual:
    id: str
    generation: int
    parent_id: str | None
    operation: str
    seed: int | None
    genome: bytes
    changed_parameters: int = 0

    def record(self):
        return {
            "id": self.id,
            "generation": self.generation,
            "parent_id": self.parent_id,
            "operation": self.operation,
            "seed": self.seed,
            "genome_b64": base64.b64encode(self.genome).decode("ascii"),
            "sha256": genome_hash(self.genome),
            "changed_parameters": self.changed_parameters,
        }

    @classmethod
    def restore(cls, record):
        fields = dict(record)
        genome = base64.b64decode(fields.pop("genome_b64"), validate=True)
        if genome_hash(genome) != fields.pop("sha256"):
            raise ValueError("Genome SHA-256 mismatch")
        unpack(genome)
        return cls(genome=genome, **fields)


def new_rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def new_individual(generation, index, rng, operation, parent=None):
    seed = None if operation == "elite" else int(rng.bit_generator.random_raw())
    if operation == "elite":
        genome, changed = parent.genome, 0
    elif operation == "mutation":
        genome, changed = mutate(parent.genome, seed)
    else:
        genome, changed = initialize(seed), 0
    return Individual(
        f"g{generation:03d}-i{index:03d}",
        generation,
        parent.id if parent else None,
        operation,
        seed,
        genome,
        changed,
    )


def initial_population(size, rng):
    return [new_individual(0, index, rng, "initial") for index in range(size)]


def evaluate_individual(individual, games, seeds):
    if not seeds or len(set(seeds)) != len(seeds) or [game["seed"] for game in games] != seeds:
        raise ValueError("Individual evaluation requires the complete common seed batch")
    if any(game["individual_id"] != individual.id for game in games):
        raise ValueError("Game owner mismatch")
    scores = [game["score"] for game in games]
    return {
        "individual_id": individual.id,
        "game_count": len(games),
        "mean_score": math.fsum(scores) / len(games),
        "best_score": max(scores),
        "max_tile": max(game["max_tile"] for game in games),
        "fitness": math.fsum(map(math.log1p, scores)) / len(games),
        "status": "evaluated",
        "end_counts": {
            reason: sum(game["end_reason"] == reason for game in games)
            for reason in ("natural_game_over", "step_cap")
        },
    }


def next_population(population, assessments, rng):
    size = len(population)
    if size < 3 or set(assessments) != {p.id for p in population}:
        raise ValueError("Selection requires a complete population evaluation")
    generation = population[0].generation + 1

    def rank(individual):
        return -assessments[individual.id]["fitness"], individual.id

    elite_count = max(1, round(size / 32))
    immigrant_count = max(1, round(size / 16))
    result = [
        new_individual(generation, index, rng, "elite", parent)
        for index, parent in enumerate(sorted(population, key=rank)[:elite_count])
    ]
    for index in range(elite_count, size - immigrant_count):
        contestants = rng.choice(size, size=3, replace=False)
        parent = min((population[i] for i in contestants), key=rank)
        result.append(new_individual(generation, index, rng, "mutation", parent))
    for index in range(size - immigrant_count, size):
        result.append(new_individual(generation, index, rng, "immigrant"))
    return result
