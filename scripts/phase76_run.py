"""Run three registered independent evolution lineages under one persistent budget."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil

# Set numerical limits before importing the engines, including when started directly.
for variable in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR"):
    os.environ[variable + "_NUM_THREADS"] = "1"

from learning_2048.gen2.evolution import new_rng  # noqa: E402
from learning_2048.gen2.live_archive import pair  # noqa: E402
from learning_2048.gen2.replay import require  # noqa: E402
from scripts.phase71_trial import exclusive_run  # noqa: E402
from scripts.phase74_train import SweepTrainer  # noqa: E402
from scripts.phase75_run import (  # noqa: E402
    GENERATIONS,
    Budget,
    StopRequested,
    StudyProgress,
    champions,
    evaluate,
)
from scripts.phase613r_store import Store, encode, sha, write_exclusive  # noqa: E402

BASE = "6fd09b9c5d53b180408234b389f5ff27b4a10cad"
RUN_IDS = tuple(f"phase76-evolution-{letter}" for letter in "abc")
ROOT = Path("runs/phase76")
RUNS = ROOT / "live"
ARTIFACTS = Path("artifacts/phase76")
PLAN = Path("configs/phase76-plan.json")
PROBES = Path("configs/phase76-probes.json")


def load_plan():
    plan = json.loads(PLAN.read_bytes())
    lineages = plan["lineages"]
    independent = plan["independent_seeds"]
    used = [plan["bootstrap_seed"], *independent]
    draws = []
    require(
        plan["schema_version"] == 1
        and plan["base_commit"] == BASE
        and plan["population_size"] == 32
        and plan["step_cap"] == 12000
        and plan["comparison_generations"] == list(GENERATIONS)
        and plan["video_seed_slot"] == 0
        and plan["bootstrap_replicates"] == 20000
        and len(independent) == 200
        and tuple(item["run_id"] for item in lineages) == RUN_IDS,
        "Invalid Phase 7.6 registration",
    )
    for item in lineages:
        batches = item["generation_seeds"]
        expected = new_rng(item["evolution_seed"]).bit_generator.random_raw(32).tolist()
        require(
            len(batches) == 100
            and all(len(batch) == 4 for batch in batches)
            and item["initialization_draws"] == expected,
            "Invalid lineup seed schedule",
        )
        used.append(item["evolution_seed"])
        used.extend(seed for batch in batches for seed in batch)
        draws.extend(expected)
    require(
        all(type(seed) is int and 2**108 <= seed < 2**109 for seed in used)
        and len(set(used)) == len(used) == 1404
        and len(set(draws)) == 96,
        "Duplicate or invalid study seed",
    )
    for name, checksum in plan["source_sha256"].items():
        body = Path(name).read_bytes().replace(b"\r\n", b"\n")
        require(sha(body) == checksum, f"Registered source changed: {name}")
    return plan


def lineage_plan(plan, run_id):
    matches = [item for item in plan["lineages"] if item["run_id"] == run_id]
    require(len(matches) == 1, "Unknown lineage")
    return {**{k: v for k, v in plan.items() if k != "lineages"}, **matches[0]}


def committed_plan():
    plan = load_plan()
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", PLAN.as_posix()], text=True
    ).strip()
    raw = subprocess.check_output(["git", "show", f"{commit}:{PLAN.as_posix()}"])
    require(json.loads(raw) == plan, "Plan differs from its preregistration")
    for name, checksum in plan["source_sha256"].items():
        body = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        require(sha(body.replace(b"\r\n", b"\n")) == checksum, f"Unregistered source: {name}")
    return plan, commit


def registration(path, identity):
    if not path.exists():
        write_exclusive(path, encode({**identity, "epoch": time.time()}))
    saved = json.loads(path.read_bytes())
    require(all(saved[k] == v for k, v in identity.items()), "Run registration changed")
    return saved


def phase_epoch():
    path = ARTIFACTS / "session.json"
    if not path.exists():
        write_exclusive(path, encode({"baseline": BASE, "start_epoch": time.time()}))
    archive = json.loads(path.read_bytes())
    require(archive["baseline"] == BASE, "Wrong phase clock")
    return archive["start_epoch"]


class StudyBudget(Budget):
    def __init__(self, epoch, start, limits):
        super().__init__(ROOT, epoch, limits)
        self.start = start

    def __call__(self):
        if time.time() - self.start >= 6900:
            raise StopRequested("Whole-phase time limit")
        super().__call__()


def train(root, plan, budget, profile):
    training = pair(root / "final", 0, 0)
    if training is None:
        progress = StudyProgress(root.name, 32, 1)
        trainer = SweepTrainer(root, plan, progress, budget, 1, reference=True)
        profile["training"] = trainer.metrics
        started = time.perf_counter()
        try:
            trainer.run()
        finally:
            profile["train_seconds"] = time.perf_counter() - started
        training = pair(root / "final", 0, 0)
    require(
        (training["generations"], training["games"], training["plan"]) == (100, 12800, plan),
        "Incomplete lineage checkpoint",
    )
    return training


def evaluation(root, plan, selected, train_final, identity, budget, profile):
    selection, people = selected
    study = pair(root / "study-final", 0, 0)
    if study is None:
        metrics = dict.fromkeys(
            (
                "encode_ns",
                "hash_ns",
                "write_verify_ns",
                "commits",
                "game_compute_ns",
                "inference_ns",
            ),
            0,
        )
        profile["independent"] = metrics
        started = time.perf_counter()
        try:
            digest = evaluate(root, plan, selection, people, metrics, budget)
        finally:
            profile["independent_seconds"] = time.perf_counter() - started
        budget()
        study = {
            "id": "study-final",
            "schema_version": 1,
            **identity,
            "training_games": train_final["games"],
            "training_sha256": train_final["equivalence_sha256"],
            "independent_games": 1000,
            "independent_sha256": digest,
            "champions_sha256": sha(encode(selection)),
        }
        Store(root / "study-final").save(0, 0, study)
    else:
        require(
            all(study[k] == v for k, v in identity.items())
            and study["training_sha256"] == train_final["equivalence_sha256"]
            and study["champions_sha256"] == sha(encode(selection))
            and study["independent_games"] == 1000,
            "Final lineage checkpoint mismatch",
        )
    return study


def run_locked(plan, identity, start, clock):
    budget = StudyBudget(clock, start, plan["limits"])
    signal.signal(signal.SIGINT, budget.interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, budget.interrupt)
    profiles = {run_id: {} for run_id in RUN_IDS}
    status = "error"
    try:
        finals = {}
        for run_id in RUN_IDS:
            budget()
            print(f"training {run_id}", flush=True)
            per_run = lineage_plan(plan, run_id)
            root = RUNS / run_id
            require(root.resolve() == root.absolute(), "Run path redirects outside the study")
            root.mkdir(exist_ok=True)
            finals[run_id] = train(root, per_run, budget, profiles[run_id])
        budget()
        selected = {
            run_id: champions(RUNS / run_id, lineage_plan(plan, run_id), register=True)
            for run_id in RUN_IDS
        }
        frozen = {
            "schema_version": 1,
            "id": "all-champions",
            "champions_sha256": {
                run_id: sha(encode(entry[0])) for run_id, entry in selected.items()
            },
        }
        saved = pair(ROOT / "all-champions", 0, 0)
        if saved is None:
            Store(ROOT / "all-champions").save(0, 0, frozen)
        else:
            require(saved == frozen, "Across-lineage frozen selection mismatch")
        completed = {}
        for run_id in RUN_IDS:
            budget()
            per_run = lineage_plan(plan, run_id)
            print(f"independent {run_id}", flush=True)
            completed[run_id] = evaluation(
                RUNS / run_id,
                per_run,
                selected[run_id],
                finals[run_id],
                {**identity, "run_id": run_id, "lineage_plan_sha256": sha(encode(per_run))},
                budget,
                profiles[run_id],
            )
        budget()
        Store(ROOT / "study-final").save(
            0,
            0,
            {"id": "phase76-final", "schema_version": 1, **identity, "lineages": completed},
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
                    "epoch_elapsed_seconds": time.time() - clock,
                    "python_sampled_peak_rss": budget.peak_rss,
                    "profiles": profiles,
                }
            ),
        )


def run():
    plan, commit = committed_plan()
    initial = json.loads((ARTIFACTS / "protection-before.json").read_bytes())
    seeds = json.loads((ARTIFACTS / "seed-audit.json").read_bytes())
    require(initial["unchanged"] and not seeds["prior_overlap"], "Input audits incomplete")
    require(ROOT.resolve() == ROOT.absolute(), "Study path redirects outside the study")
    RUNS.mkdir(parents=True, exist_ok=True)
    with exclusive_run(ROOT / "study.lock"):
        identity = {"source_commit": commit, "plan_sha256": sha(encode(plan))}
        if pair(ROOT / "study-final", 0, 0) is not None:
            print("Study already complete", flush=True)
            return
        start = phase_epoch()
        require(time.time() - start < 6900, "Whole-phase budget exhausted")
        clock = registration(ROOT / "registration.json", identity)["epoch"]
        run_locked(plan, identity, start, clock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    run()


if __name__ == "__main__":
    main()
