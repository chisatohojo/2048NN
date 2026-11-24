"""Validate frozen assets, seed separation and the committed Phase 7.1 trial."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from learning_2048.gen2.evolution import Individual, initial_population, new_rng, next_population
from learning_2048.gen2.game import replay
from learning_2048.gen2.network import GENOME_BYTES, Policy
from scripts.phase70_support import budget, write_json
from scripts.phase71_guard import BASE, ROOT, RUN
from scripts.phase71_trial import aggregate, lineage, read_games, registered_plan
from scripts.phase613r_store import Store
from scripts.phase620_guard import digest

MANIFEST = Path("runs/phase70/historical-before.jsonl")
FROZEN = Path("artifacts/phase70")


def load(path):
    return json.loads(path.read_bytes())


def protection():
    expected = load(FROZEN / "historical-before.json")
    if digest(MANIFEST) != expected["manifest_sha256"]:
        raise ValueError("Frozen manifest SHA-256 mismatch")
    count = total = 0
    with MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            file, size, sha256 = json.loads(line)
            path = Path(file)
            if path.stat().st_size != size or digest(path) != sha256:
                raise ValueError(f"Historical asset mismatch: {file}")
            count += 1
            total += size
            if count % 10000 == 0:
                budget()
                print(f"verified={count}", flush=True)
    if count != expected["files"] or total != expected["bytes"]:
        raise ValueError("Frozen manifest totals mismatch")
    write_json(
        ROOT / "final-protection.json",
        {"manifest_sha256": digest(MANIFEST), "files": count, "bytes": total, "unchanged": True},
    )


def seed_audit(plan):
    index = load(FROZEN / "freeze-index.json")
    entry = index["seed_ledger"]
    path = Path(entry["path"])
    actual = digest(path)
    if actual != entry["sha256"]:
        raise ValueError("Frozen seed ledger SHA-256 mismatch")
    ledger = load(path)
    if len(ledger["entries"]) != 6637 or ledger["counts"]["metadata_failures"]:
        raise ValueError("Frozen seed ledger inventory mismatch")
    highest = 0
    for entry in ledger["entries"]:
        last = None
        count = 0
        for lo, hi in entry["exact_recorded_intervals_inclusive"]:
            if lo > hi or (last is not None and lo <= last):
                raise ValueError("Frozen seed ledger interval mismatch")
            last = hi
            count += hi - lo + 1
            highest = max(highest, hi)
        if count != entry["unique_values"]:
            raise ValueError("Frozen seed ledger count mismatch")
    groups = [*plan["generation_seeds"], plan["independent_reserved_seeds"]]
    flat = [seed for batch in groups for seed in batch]
    if len(set(flat)) != len(flat) or min(flat) <= max(2**64 - 1, highest):
        raise ValueError("New seed namespaces overlap")
    low, high = plan["technical_seed_range_inclusive"]
    if low <= 2**64 - 1 or any(low <= candidate <= high for candidate in flat):
        raise ValueError("Technical seed range overlaps game seeds")
    write_json(
        ROOT / "seed-audit.json",
        {
            "ledger_sha256": actual,
            "entries": len(ledger["entries"]),
            "highest_recorded_seed": highest,
            "selection_game_seeds": sum(map(len, plan["generation_seeds"])),
            "independent_reserved_unused_seeds": plan["independent_reserved_seeds"],
            "overlap_detected": False,
        },
    )


def benchmark(population):
    policy = Policy(population[0].genome)
    rng = new_rng(0)
    boards = [
        tuple(2 ** int(rank) if rank else 0 for rank in row)
        for row in rng.integers(0, 17, (256, 16))
    ]
    timings = {}
    for function in (policy.reference_logits, policy.logits):
        for board in boards:
            function(board)
        before = time.perf_counter_ns()
        for _ in range(20):
            for board in boards:
                function(board)
        timings[function.__name__ + "_mean_us"] = (
            (time.perf_counter_ns() - before) / (20 * len(boards)) / 1000
        )
    timings["max_absolute_difference"] = max(
        float(np.max(np.abs(policy.reference_logits(board) - policy.logits(board))))
        for board in boards
    )
    return timings


def results():
    plan = registered_plan()
    root = RUN / "pilot"
    states = Store(root / "populations").load()
    result_records = Store(root / "results").load()
    rng = new_rng(plan["evolution_seed"])
    population = initial_population(plan["population_size"], rng)
    if len(states) != len(result_records) or len(states) != len(plan["generation_seeds"]):
        raise ValueError("Incomplete technical trial")
    # Restore the immutable recorded populations for ownership checks of the game ledger.
    population_by_generation = {
        index: [Individual.restore(p) for p in state["population"]]
        for index, (_, state) in enumerate(states)
    }
    games = read_games(Store(root / "games"), plan, population_by_generation)
    summaries = []
    prior_best = 0
    mutations = []
    slots = plan["population_size"] * len(plan["generation_seeds"][0])
    for index, ((_, state), (_, result), seeds) in enumerate(
        zip(states, result_records, plan["generation_seeds"], strict=True)
    ):
        if state["population"] != [p.record() for p in population]:
            raise ValueError("Regenerated genome or parent diverged")
        if state["rng"] != rng.bit_generator.state or state["plan"] != plan:
            raise ValueError("Evolution RNG/plan diverged")
        if state["events"][-len(lineage(population)) :] != lineage(population):
            raise ValueError("Lineage event mismatch")
        mutations.extend(p.changed_parameters for p in population if p.operation == "mutation")
        rows = [games[index, slot] for slot in range(slots)]
        for row in rows:
            budget()
            replay(row["game"], plan["step_cap"])
        assessments, summary, events, representative = aggregate(
            population, rows, seeds, prior_best
        )
        if any(result["report"][key] != value for key, value in summary.items()):
            raise ValueError("Generation aggregates diverged")
        if result["events"][:-1] != events:
            raise ValueError("Individual or record event mismatch")
        frames = []
        replay(representative["game"], plan["step_cap"], frame_sink=frames.append)
        if result["representative"] != {"game_id": representative["id"], "frames": frames}:
            raise ValueError("Representative replay mismatch")
        prior_best = summary["historical_best"]
        assessments_table = summary.pop("assessments")
        best = min(assessments_table, key=lambda row: (-row["fitness"], row["individual_id"]))
        summaries.append(
            {
                **summary,
                "best_fitness": best["fitness"],
                "generation_seconds": result["report"]["generation_seconds"],
            }
        )
        if index + 1 < len(states):
            population = next_population(population, assessments, rng)
        print(f"replayed and audited generation {index}", flush=True)
    total_steps = sum(row["game"]["step_count"] for row in games.values())
    checkpoint = result_records[-1][1]["checkpoint_seconds"]
    files = [p for p in root.rglob("*") if p.is_file()]
    write_json(
        ROOT / "pilot-results.json",
        {
            "generations": summaries,
            "recorded_games_replayed": len(games),
            "recorded_steps_replayed": total_steps,
            "mutant_count": len(mutations),
            "mutant_changed_parameters_min": min(mutations),
            "mutant_changed_parameters_max": max(mutations),
            "one_genome_bytes": GENOME_BYTES,
            "population_genome_bytes": GENOME_BYTES * plan["population_size"],
            "mean_inference_us": sum(row["timing"]["inference_ns"] for row in games.values())
            / total_steps
            / 1000,
            "mean_game_ms": sum(row["timing"]["game_ns"] for row in games.values())
            / len(games)
            / 1_000_000,
            "checkpoint_count_timed": len(checkpoint),
            "checkpoint_mean_ms": sum(checkpoint) / len(checkpoint) * 1000 if checkpoint else None,
            "checkpoint_max_ms": max(checkpoint) * 1000 if checkpoint else None,
            "run_files": len(files),
            "run_bytes": sum(p.stat().st_size for p in files),
            "forward_comparison": benchmark(population_by_generation[0]),
        },
    )


def test_suite():
    import scripts.check_phase621 as check

    os.environ["PYTEST_ADDOPTS"] = "-p no:cacheprovider"
    temp = (RUN / "test-temp").resolve()
    temp.mkdir()
    os.environ["TMP"] = str(temp)
    os.environ["TEMP"] = str(temp)
    check.ROOT, check.RUN = ROOT, RUN
    sys.argv = ["check", "full"]
    check.main()


def formatting():
    pattern = "Would reformat: "
    base_files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE], text=True
    ).splitlines()
    python = [name for name in base_files if name.endswith(".py")]
    command = [sys.executable, "-m", "ruff", "format", "--check"]

    def findings(args):
        result = subprocess.run([*command, *args], capture_output=True, text=True, check=False)
        if result.returncode not in (0, 1):
            raise ValueError(result.stderr)
        return sorted(
            line.removeprefix(pattern)
            for line in result.stdout.splitlines()
            if line.startswith(pattern)
        )

    existing, whole = findings(python), findings(["."])
    if existing != whole:
        raise ValueError("Formatting findings changed relative to the frozen base")
    write_json(ROOT / "formatting.json", {"existing_findings": existing, "new_findings": []})


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "seeds":
        seed_audit(load(Path("configs/phase71-plan.json")))
    else:
        {
            "protection": protection,
            "results": results,
            "pytest": test_suite,
            "formatting": formatting,
        }[action]()
