"""Preregistered Phase 7.1 trial, with immutable per-game and per-generation commits."""

import argparse
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from learning_2048.gen2.evolution import (
    Individual,
    evaluate_individual,
    initial_population,
    new_rng,
    next_population,
)
from learning_2048.gen2.game import SCHEMA, event, play, replay
from learning_2048.gen2.network import genome_hash
from scripts.phase70_support import budget
from scripts.phase71_guard import RUN
from scripts.phase613r_store import Store, sha

PLAN_PATH = Path("configs/phase71-plan.json")


@contextmanager
def exclusive_run(path):
    """OS lock is released on exit or process death. The lock file is retained."""
    if os.name == "nt":
        import msvcrt
    else:
        import fcntl
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def game_id(generation, slot):
    return f"g{generation:03d}-game{slot:05d}"


def save_state(store, plan, population, rng, reports, events, elapsed_base, started):
    generation = population[0].generation
    state = {
        "id": f"generation-{generation}",
        "schema_version": SCHEMA,
        "generation": generation,
        "plan": plan,
        "population": [p.record() for p in population],
        "rng": rng.bit_generator.state,
        "reports": reports,
        "events": events,
        "cumulative_seconds": elapsed_base + time.monotonic() - started,
    }
    before = time.perf_counter()
    store.save(generation, 0, state)
    return time.perf_counter() - before


def lineage(population):
    events = []
    for individual in population:
        fields = {
            "individual_id": individual.id,
            "parent_id": individual.parent_id,
            "generation": individual.generation,
        }
        if individual.parent_id:
            events.append(event("parent_selected", operation=individual.operation, **fields))
        if individual.operation == "mutation":
            events.append(
                event(
                    "mutation",
                    seed=individual.seed,
                    changed_parameters=individual.changed_parameters,
                    **fields,
                )
            )
        events.append(
            event(
                "individual_created",
                operation=individual.operation,
                seed=individual.seed,
                genome_sha256=genome_hash(individual.genome),
                **fields,
            )
        )
    return events


def read_games(store, plan, populations):
    games = {}
    batches = plan["generation_seeds"]
    for ref, row in store.iter_records():
        generation, slot = ref["index"], ref["sequence"]
        seeds = batches[generation]
        index, seed_index = divmod(slot, len(seeds))
        individual = populations[generation][index]
        game = row["game"]
        if (
            row["id"] != game_id(generation, slot)
            or game["generation"] != generation
            or game["individual_id"] != individual.id
            or game["seed"] != seeds[seed_index]
            or row["genome_sha256"] != genome_hash(individual.genome)
        ):
            raise ValueError("Committed game does not match the fixed task schedule")
        games[generation, slot] = row
    # A resumed run may have a partial generation, but cannot have holes.
    slots_per_generation = plan["population_size"] * len(batches[0])
    if list(games) != [divmod(i, slots_per_generation) for i in range(len(games))]:
        raise ValueError("Committed game schedule has gaps")
    return games


def aggregate(population, rows, seeds, best_score):
    assessments = {}
    events = []
    for index, individual in enumerate(population):
        batch = rows[index * len(seeds) : (index + 1) * len(seeds)]
        result = evaluate_individual(individual, [row["game"] for row in batch], seeds)
        assessments[individual.id] = result
        for row in batch:
            score = row["game"]["score"]
            if score > best_score:
                best_score = score
                events.append(event("record_updated", game_id=row["id"], score=score))
        events.append(event("individual_evaluated", **result))
    best = max(rows, key=lambda row: row["game"]["score"])
    total_steps = sum(row["game"]["step_count"] for row in rows)
    generation = population[0].generation
    report = {
        "generation": generation,
        "games": len(rows),
        "mean_score": sum(item["game"]["score"] for item in rows) / len(rows),
        "best_score": best["game"]["score"],
        "max_tile": max(item["game"]["max_tile"] for item in rows),
        "steps": total_steps,
        "mean_inference_us": sum(item["timing"]["inference_ns"] for item in rows)
        / total_steps
        / 1_000,
        "mean_game_ms": sum(item["timing"]["game_ns"] for item in rows) / len(rows) / 1_000_000,
        "historical_best": best_score,
        "representative_game_id": best["id"],
        "natural_ends": sum(row["game"]["end_reason"] == "natural_game_over" for row in rows),
        "assessments": list(assessments.values()),
    }
    return assessments, report, events, best


def run_trial(root, plan, *, stop_after=None, check_budget=lambda: None):
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_run(root / "run.lock"):
        return _run_locked(root, plan, stop_after, check_budget)


def _run_locked(root, plan, stop_after, check_budget):
    started = time.monotonic()
    states = Store(root / "populations")
    game_store = Store(root / "games")
    results = Store(root / "results")
    saved = states.load()
    rng = new_rng(plan["evolution_seed"])
    checkpoint_seconds = []
    if not saved:
        population = initial_population(plan["population_size"], rng)
        checkpoint_seconds.append(
            save_state(states, plan, population, rng, [], lineage(population), 0, started)
        )
        saved = states.load()
    populations = {}
    for index, (ref, state) in enumerate(saved):
        if state["plan"] != plan or ref["index"] != index or state["generation"] != index:
            raise ValueError("Population checkpoint disagrees with registered plan or sequence")
        population = [Individual.restore(record) for record in state["population"]]
        if [p.id for p in population] != [
            f"g{index:03d}-i{i:03d}" for i in range(plan["population_size"])
        ] or any(p.generation != index for p in population):
            raise ValueError("Population identity mismatch")
        populations[index] = population
    existing = read_games(game_store, plan, populations)
    state = saved[-1][1]
    rng.bit_generator.state = state["rng"]
    reports = state["reports"]
    committed_reports = results.load()
    generation_count = len(plan["generation_seeds"])
    for index, (ref, result) in enumerate(committed_reports):
        if ref["index"] != index or result["report"]["generation"] != index:
            raise ValueError("Invalid result sequence")
    if not len(saved) - 1 <= len(committed_reports) <= len(saved) <= generation_count:
        raise ValueError("Result/population boundary mismatch")
    slots = plan["population_size"] * len(plan["generation_seeds"][0])
    if len(existing) < len(committed_reports) * slots:
        raise ValueError("A completed generation is missing committed games")
    if reports != [item["report"] for _, item in committed_reports[: len(saved) - 1]]:
        raise ValueError("Saved population does not match committed generation results")
    elapsed_base = max(
        [state["cumulative_seconds"], *(row["cumulative_seconds"] for row in existing.values())]
    )
    if len(committed_reports) == generation_count:
        return committed_reports[-1][1]
    budget_start = len(existing)
    progress_best = reports[-1]["historical_best"] if reports else 0
    for generation in range(state["generation"], generation_count):
        generation_started = time.monotonic()
        prior_generation_seconds = max(
            (
                row["generation_seconds"]
                for (saved_generation, _), row in existing.items()
                if saved_generation == generation
            ),
            default=0,
        )
        seeds = plan["generation_seeds"][generation]
        rows = []
        for i, individual in enumerate(population):
            for index, seed in enumerate(seeds):
                check_budget()
                slot = i * len(seeds) + index
                row = existing.get((generation, slot))
                if row is None:
                    if stop_after is not None and len(existing) - budget_start >= stop_after:
                        return None
                    game, timing = play(individual, seed, plan["step_cap"])
                    row = {
                        "id": game_id(generation, slot),
                        "game": game,
                        "timing": timing,
                        "genome_sha256": genome_hash(individual.genome),
                        "cumulative_seconds": elapsed_base + time.monotonic() - started,
                        "generation_seconds": (
                            prior_generation_seconds + time.monotonic() - generation_started
                        ),
                    }
                    before = time.perf_counter()
                    game_store.save(generation, slot, row)
                    checkpoint_seconds.append(time.perf_counter() - before)
                    existing[generation, slot] = row
                rows.append(row)
            if (i + 1) % 8 == 0 or i + 1 == len(population):
                scores = [row["game"]["score"] for row in rows]
                print(
                    f"gen={generation} evaluated={i + 1}/{len(population)} "
                    f"mean={sum(scores) / len(scores):.2f} best={max(scores)} "
                    f"tile={max(row['game']['max_tile'] for row in rows)} "
                    f"record={max(progress_best, max(scores))} "
                    f"elapsed={elapsed_base + time.monotonic() - started:.2f}s "
                    f"segment={time.monotonic() - generation_started:.2f}s",
                    flush=True,
                )
        assessments, report, events, representative = aggregate(
            population, rows, seeds, progress_best
        )
        progress_best = report["historical_best"]
        frames = []
        replay(representative["game"], plan["step_cap"], frame_sink=frames.append)
        report["generation_seconds"] = (
            prior_generation_seconds + time.monotonic() - generation_started
        )
        result = {
            "id": f"result-{generation}",
            "schema_version": SCHEMA,
            "report": report,
            "events": events + [event("generation_evaluated", generation=generation)],
            "representative": {"game_id": representative["id"], "frames": frames},
        }
        if generation == generation_count - 1:
            result["checkpoint_seconds"] = checkpoint_seconds
        if generation >= len(committed_reports):
            before = time.perf_counter()
            results.save(generation, 0, result)
            checkpoint_seconds.append(time.perf_counter() - before)
        else:
            result = committed_reports[generation][1]
            report = result["report"]
        reports = [*reports, report]
        if generation + 1 < generation_count:
            population = next_population(population, assessments, rng)
            checkpoint_seconds.append(
                save_state(
                    states,
                    plan,
                    population,
                    rng,
                    reports,
                    [event("generation_transition", generation=generation + 1)]
                    + lineage(population),
                    elapsed_base,
                    started,
                )
            )
    return result


def registered_plan():
    body = PLAN_PATH.read_bytes()
    committed = subprocess.check_output(["git", "show", f"HEAD:{PLAN_PATH.as_posix()}"])
    if body.replace(b"\r\n", b"\n") != committed.replace(b"\r\n", b"\n"):
        raise ValueError("Run requires the committed preregistration")
    plan = json.loads(body)
    for path, expected in plan["source_sha256"].items():
        if sha(Path(path).read_bytes().replace(b"\r\n", b"\n")) != expected:
            raise ValueError(f"Registered source hash differs: {path}")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("pilot",))
    args = parser.parse_args()
    root = RUN / args.name
    if RUN.resolve() != RUN.absolute() or root.resolve() != root.absolute():
        raise ValueError("Run path redirects outside its dedicated directory")
    budget()
    run_trial(root, registered_plan(), check_budget=budget)


if __name__ == "__main__":
    main()
