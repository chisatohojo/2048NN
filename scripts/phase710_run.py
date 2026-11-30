"""Run the registered technical gate or the three-lineage experiment."""

import argparse
import json
import signal
import time

import psutil
import torch

from learning_2048.gen2.game import replay
from learning_2048.gen2.live_archive import pair
from scripts.phase71_trial import exclusive_run
from scripts.phase76_run import registration
from scripts.phase613r_store import Store, encode, sha, write_exclusive
from scripts.phase710_config import (
    ARTIFACTS,
    ROOT,
    RUN,
    TECH,
    Budget,
    StopRequested,
    certified_sources,
    load_plan,
    require,
)
from scripts.phase710_experiment import (
    checkpoint_identity,
    checkpoint_rows,
    conditions,
    evaluate,
    seal,
    train,
)
from scripts.phase710_monitor import preflight_cost


def technical_projection(plan, training, results):
    window = plan["projection"]
    factor = window["moves_multiplier"]
    reference_steps = max(
        window["training_min_moves"], factor * training["steps"] / training["games"]
    )
    train_seconds = 3000 * reference_steps * training["seconds"] / training["steps"]
    projected = {}
    for name, row in results.items():
        role = (
            "neural" if name.startswith("technical-") else ("ga" if name == "ga-899" else "legacy")
        )
        future_games = 600 if role == "neural" else 200
        average = max(window[f"{role}_min_moves"], factor * row["steps"] / row["games"])
        projected[name] = future_games * average * row["seconds"] / row["steps"]
    return train_seconds, projected


def compare_technical_runs(spec, tables, seeds):
    initial = ROOT / "first-attempt" / "technical"

    def training_archive(root):
        return [
            (row["games"], row["updates"], row["learner"])
            for _, row in Store(root / spec["id"] / "checkpoints").iter_records()
        ]

    require(training_archive(initial) == training_archive(TECH), "Technical training changed")
    for name in tables:
        for slot in range(len(seeds)):
            old, current = (pair(root / "evaluation" / name, slot, 0) for root in (initial, TECH))
            for key in ("game", "nodes", "leaves", "tie_rng_final", "model_sha256"):
                require(old[key] == current[key], f"Optimized replay differs: {name}/{slot}/{key}")
    return 24 + len(tables) * len(seeds)


def tech(plan, source):
    stamp = registration(
        ROOT / "technical-clock.json", {"source": source, "plan": sha(encode(plan))}
    )
    budget = Budget(plan, stamp["epoch"], preflight_cost())
    spec = plan["technical_lineage"]
    with exclusive_run(ROOT / "technical.lock"):
        measured = train(TECH / spec["id"], plan, spec, source, budget)
        require(measured["games"] == 24 and measured["updates"] > 0, "Technical TD did not update")
        seeds = plan["technical_evaluation_seeds"]
        tables = evaluate(
            TECH / "evaluation",
            seeds,
            plan["step_cap"],
            conditions(TECH, plan, [spec]),
            budget,
            warm=True,
        )
        require(len(tables) == 9, "Technical controls are incomplete")
        equivalent_games = compare_technical_runs(spec, tables, seeds)
        identity = checkpoint_identity(plan, spec, source)
        for _, record in checkpoint_rows(TECH / spec["id"], identity):
            for row in record["games"]:
                replay(row["game"], plan["step_cap"])
        for name in tables:
            for slot in range(len(seeds)):
                replay(pair(TECH / "evaluation" / name, slot, 0)["game"], plan["step_cap"])
        training_seconds, evaluation = technical_projection(plan, measured, tables)
        window = plan["projection"]
        projected_evaluation = sum(evaluation.values())
        projected_total = (
            budget.elapsed + training_seconds + projected_evaluation + window["allowance_seconds"]
        )
        passed = (
            training_seconds <= window["train_seconds"]
            and projected_evaluation <= window["evaluation_seconds"]
            and projected_total <= window["total_seconds"]
        )
        write_exclusive(
            ARTIFACTS / "technical-gate.json",
            encode(
                {
                    "passed": passed,
                    "commit": source,
                    "train": measured,
                    "evaluation": tables,
                    "projected_training_seconds": training_seconds,
                    "projected_evaluation_seconds": projected_evaluation,
                    "projected_evaluation_by_condition": evaluation,
                    "projected_total_seconds": projected_total,
                    "technical_seconds": budget.elapsed,
                    "peak_python_rss_sample": budget.peak,
                    "replays_verified": 24 + len(tables) * len(seeds),
                    "unchanged_games_after_runtime_optimization": equivalent_games,
                }
            ),
        )
        print(
            f"Projection train={training_seconds:.1f}s eval={projected_evaluation:.1f}s "
            f"passed={passed}",
            flush=True,
        )


def run(plan, source):
    proof = json.loads((ARTIFACTS / "technical-gate.json").read_bytes())
    monitor = json.loads((ARTIFACTS / "technical-resources.json").read_bytes())
    historical = json.loads((ARTIFACTS / "protection-before.json").read_bytes())
    checks = json.loads((ARTIFACTS / "unit-gate.json").read_bytes())
    charged = monitor["seconds"] + monitor["prior_seconds_charged"]
    require(
        proof["commit"] == source
        and proof["passed"]
        and proof["unchanged_games_after_runtime_optimization"] == 60
        and monitor["returncode"] == 0
        and charged < plan["limits"]["tech_soft"]
        and proof["projected_total_seconds"] + charged - proof["technical_seconds"]
        < plan["projection"]["total_seconds"]
        and historical["unchanged"]
        and checks["passed"]
        and checks["source_commit"] == source,
        "Required technical or protection gate did not pass",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    require(RUN.resolve() == RUN.absolute(), "Run is outside its registered directory")
    with exclusive_run(ROOT / "study.lock"):
        if pair(RUN / "final", 0, 0) is not None:
            print("Study is already complete", flush=True)
            return
        identity = {
            "source": source,
            "plan": sha(encode(plan)),
            "technical_seconds": charged,
        }
        stamp = registration(ROOT / "registration.json", identity)
        budget = Budget(plan, stamp["epoch"], charged)
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        records, evaluation = {}, {}
        status = "error"
        try:
            budget.stage = "train"
            specs = plan["lineages"]
            for spec in specs:
                records[spec["id"]] = train(RUN / spec["id"], plan, spec, source, budget)
            require(
                sum(row["games"] for row in records.values()) == 3000, "Training is not complete"
            )
            budget.stage = "evaluation"
            budget()
            entries = list(conditions(RUN, plan, specs))
            selected = {name: digest for name, _, digest in entries}
            require(len(selected) == 15, "Registered evaluation requires all fifteen conditions")
            seal(RUN / "selected", 0, {"id": "selection-frozen", "models": selected, **identity})
            evaluation = evaluate(
                RUN / "evaluation", plan["evaluation_seeds"], plan["step_cap"], entries, budget
            )
            budget()
            require(
                sum(row["games"] for row in evaluation.values()) == 3000,
                "Evaluation is not complete",
            )
            seal(
                RUN / "final",
                0,
                {
                    "id": "study-final",
                    **identity,
                    "train_games": 3000,
                    "evaluation_games": 3000,
                    "models": selected,
                },
            )
            status = "complete"
        except StopRequested as error:
            status = str(error)
            raise SystemExit(status) from error
        finally:
            write_exclusive(
                ROOT / f"segment-{time.time_ns()}.json",
                encode(
                    {
                        "status": status,
                        "elapsed_seconds_including_technical": budget.elapsed,
                        "peak_python_rss_sample": budget.peak,
                        "train": records,
                        "evaluation": evaluation,
                    }
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("technical", "study"))
    args = parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = load_plan()
    source = certified_sources(plan)
    if args.stage == "technical":
        tech(plan, source)
    else:
        run(plan, source)


if __name__ == "__main__":
    main()
