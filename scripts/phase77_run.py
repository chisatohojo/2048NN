"""Run the registered matched-lineage intervention under a single persistent clock."""

import json
import signal
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import psutil

from learning_2048.gen2.evolution import Individual
from learning_2048.gen2.game import play
from learning_2048.gen2.lineage_cap import FOUNDER_CAP
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.replay import require
from scripts.phase71_trial import exclusive_run
from scripts.phase74_train import TimedStore
from scripts.phase75_run import StopRequested, StudyProgress, select_champion
from scripts.phase76_run import (
    RUN_IDS as CONTROL_IDS,
)
from scripts.phase76_run import (
    RUNS as CONTROL_RUNS,
)
from scripts.phase76_run import (
    StudyBudget,
    registration,
)
from scripts.phase76_run import (
    committed_plan as committed_control,
)
from scripts.phase76_run import (
    lineage_plan as control_lineage,
)
from scripts.phase77_train import CappedTrainer
from scripts.phase613r_store import Store, encode, sha, write_exclusive

BASE = "b7a78085c95dc447ac5b12c9292aba220d7769ea"
RUN_IDS = tuple(f"phase77-lineage-cap-{letter}" for letter in "abc")
ROOT = Path("runs/phase77")
RUNS = ROOT / "live"
ARTIFACTS = Path("artifacts/phase77")
PLAN = Path("configs/phase77-plan.json")
ROLES = ("initial", "control", "capped")


def load_plan():
    plan = json.loads(PLAN.read_bytes())
    seeds = [plan["bootstrap_seed"], *plan["independent_seeds"]]
    require(
        plan["schema_version"] == 1
        and plan["base_commit"] == BASE
        and plan["pairs"] == dict(zip(RUN_IDS, CONTROL_IDS, strict=True))
        and plan["founder_cap"] == FOUNDER_CAP
        and plan["video_seed_slot"] == 0
        and plan["bootstrap_replicates"] == 20000
        and len(seeds) == len(set(seeds)) == 201
        and all(type(s) is int and 2**108 <= s < 2**109 for s in seeds),
        "Invalid Phase 7.7 registration",
    )
    for name, checksum in plan["source_sha256"].items():
        require(
            source_sha(Path(name).read_bytes()) == checksum, f"Registered source changed: {name}"
        )
    return plan


def source_sha(body):
    return sha(body.replace(b"\r\n", b"\n"))


def committed_plan():
    plan = load_plan()
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", PLAN.as_posix()], text=True
    ).strip()
    raw = subprocess.check_output(["git", "show", f"{commit}:{PLAN.as_posix()}"])
    require(json.loads(raw) == plan, "Working plan differs from registration")
    for name, checksum in plan["source_sha256"].items():
        raw = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        require(source_sha(raw) == checksum, f"Unregistered source: {name}")
    return plan, commit


def intervention_plan(plan, control, run_id):
    source = control_lineage(control, plan["pairs"][run_id])
    return {
        **source,
        "run_id": run_id,
        "control_id": plan["pairs"][run_id],
        "founder_cap": plan["founder_cap"],
        "independent_seeds": plan["independent_seeds"],
    }


def champion(root, generation):
    state = pair(root / "populations", generation, 0)
    report = pair(root / "results", generation, 0)["report"]
    winner = select_champion(report["assessments"])
    [member] = [p for p in state["population"] if p["id"] == winner["individual_id"]]
    return member, winner["fitness"]


def champions(capped, control):
    initial, fitness = champion(control, 0)
    require((initial, fitness) == champion(capped, 0), "The generation-0 champion differs")
    team = [(initial, fitness), champion(control, 99), champion(capped, 99)]
    info, people = [], []
    for role, (member, score) in zip(ROLES, team, strict=True):
        info.append(
            {
                "role": role,
                "generation": member["generation"],
                "run_id": capped.name if role == "capped" else control.name,
                "individual_id": member["id"],
                "sha256": member["sha256"],
                "selection_fitness": score,
            }
        )
        people.append(Individual.restore(member))
    return {"schema_version": 1, "id": "registered-champions", "champions": info}, people


def matched_initial(capped, control):
    a, b = (pair(root / "populations", 0, 0) for root in (control, capped))
    return (
        a["population"] == b["population"]
        and a["rng"] == b["rng"]
        and a["plan"]["generation_seeds"] == b["plan"]["generation_seeds"]
        and a["plan"]["evolution_seed"] == b["plan"]["evolution_seed"]
    )


def check_evaluation(row, info, slot, seed):
    game = row["game"]
    require(
        row["schema_version"] == game["schema_version"] == 1
        and row["id"] == f"{info['role']}-eval{slot:05d}"
        and row["role"] == info["role"]
        and row["genome_sha256"] == info["sha256"]
        and game["generation"] == info["generation"]
        and game["individual_id"] == info["individual_id"]
        and game["seed"] == seed,
        "Independent evaluation identity mismatch",
    )


def evaluate(root, plan, selected, metrics, budget):
    frozen, people = selected
    directory = root / "independent"
    directory.mkdir(exist_ok=True)
    require(
        all(p.is_dir() and p.name in ROLES for p in directory.iterdir()),
        "Unknown independent evaluation shard",
    )
    digest = sha256()
    for index, (info, person) in enumerate(zip(frozen["champions"], people, strict=True)):
        role = info["role"]
        seeds = plan["independent_seeds"]
        saved = layout(directory, role)
        require(
            saved == [(index, slot) for slot in range(len(saved))] and len(saved) <= len(seeds),
            "Independent evaluation checkpoint gap",
        )
        store = TimedStore(directory / role, metrics)
        for slot, seed in enumerate(seeds):
            budget()
            if slot < len(saved):
                row = pair(store.root, index, slot)
            else:
                game, timing = play(person, seed, plan["step_cap"])
                row = {
                    "id": f"{role}-eval{slot:05d}",
                    "schema_version": 1,
                    "role": role,
                    "game": game,
                    "genome_sha256": info["sha256"],
                    "timing": timing,
                }
                check_evaluation(row, info, slot, seed)
                store.save(index, slot, row)
                metrics["game_compute_ns"] += timing["game_ns"]
                metrics["inference_ns"] += timing["inference_ns"]
            check_evaluation(row, info, slot, seed)
            digest.update(encode(row["game"]))
        print(f"independent {root.name} {role}: {len(seeds)}", flush=True)
    return digest.hexdigest()


def save_once(root, record):
    saved = pair(root, 0, 0)
    if saved is None:
        Store(root).save(0, 0, record)
    else:
        require(saved == record, f"Committed record differs: {root.name}")


def train(root, plan, budget, profile):
    final = pair(root / "final", 0, 0)
    if final is None:
        progress = StudyProgress(root.name, 32, 1)
        initial = pair(CONTROL_RUNS / plan["control_id"] / "populations", 0, 0)
        trainer = CappedTrainer(
            root, plan, progress, budget, 1, reference=True, expected_initial=initial
        )
        profile["training"] = trainer.metrics
        start = time.perf_counter()
        try:
            trainer.run()
        finally:
            profile["train_seconds"] = time.perf_counter() - start
        final = pair(root / "final", 0, 0)
    require(
        (final["generations"], final["games"], final["plan"]) == (100, 12800, plan),
        "Incomplete intervention training checkpoint",
    )
    return final


def complete_lineage(root, local, identity, training, chosen, budget, profile):
    fixed = {
        "id": "study-final",
        "schema_version": 1,
        **identity,
        "run_id": root.name,
        "training_games": 12800,
        "training_sha256": training["equivalence_sha256"],
        "champions_sha256": sha(encode(chosen[0])),
        "independent_games": 600,
    }
    saved = pair(root / "study-final", 0, 0)
    if saved is not None:
        require(all(saved[k] == v for k, v in fixed.items()), "Lineage final changed")
        return saved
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
    start = time.perf_counter()
    try:
        digest = evaluate(root, local, chosen, metrics, budget)
    finally:
        profile["independent_seconds"] = time.perf_counter() - start
    budget()
    final = {**fixed, "independent_sha256": digest}
    save_once(root / "study-final", final)
    return final


def study(plan, control, identity, budget, profiles):
    locals_by_id = {run_id: intervention_plan(plan, control, run_id) for run_id in RUN_IDS}
    finals = {}
    for run_id, local in locals_by_id.items():
        budget()
        print(f"training {run_id}", flush=True)
        root = RUNS / run_id
        require(root.resolve() == root.absolute(), "Unexpected archive location")
        root.mkdir(exist_ok=True)
        finals[run_id] = train(root, local, budget, profiles[run_id])
        require(
            matched_initial(root, CONTROL_RUNS / local["control_id"]),
            "Intervention does not match its control",
        )
    budget()
    chosen = {}
    for run_id, local in locals_by_id.items():
        chosen[run_id] = champions(RUNS / run_id, CONTROL_RUNS / local["control_id"])
        save_once(RUNS / run_id / "champions", chosen[run_id][0])
    save_once(
        ROOT / "all-champions",
        {
            "schema_version": 1,
            "id": "all-champions",
            "champions_sha256": {run_id: sha(encode(entry[0])) for run_id, entry in chosen.items()},
        },
    )
    completed = {}
    for run_id, local in locals_by_id.items():
        budget()
        completed[run_id] = complete_lineage(
            RUNS / run_id, local, identity, finals[run_id], chosen[run_id], budget, profiles[run_id]
        )
    save_once(
        ROOT / "study-final",
        {"schema_version": 1, "id": "phase77-final", **identity, "lineages": completed},
    )


def run():
    plan, commit = committed_plan()
    control, _ = committed_control()
    proof = json.loads((ARTIFACTS / "control-audit.json").read_bytes())
    protect = json.loads((ARTIFACTS / "protection-before.json").read_bytes())
    require(
        proof["matched_before_training"]
        and proof["old_training_games_verified"] == 38400
        and proof["seed_overlap_only_registered_matches"]
        and protect["unchanged"],
        "Input audits incomplete",
    )
    require(ROOT.resolve() == ROOT.absolute(), "Unexpected study location")
    RUNS.mkdir(parents=True, exist_ok=True)
    with exclusive_run(ROOT / "study.lock"):
        identity = {"source_commit": commit, "plan_sha256": sha(encode(plan))}
        if pair(ROOT / "study-final", 0, 0) is not None:
            print("Study already complete", flush=True)
            return
        session = json.loads((ARTIFACTS / "session.json").read_bytes())
        require(session["baseline"] == BASE, "Wrong phase clock")
        start = session["start_epoch"]
        require(time.time() - start < 6900, "Whole-phase budget exhausted")
        clock = registration(ROOT / "registration.json", identity)["epoch"]
        budget = StudyBudget(clock, start, plan["limits"])
        budget.root = ROOT
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        profiles = {run_id: {} for run_id in RUN_IDS}
        status = "error"
        try:
            study(plan, control, identity, budget, profiles)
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


if __name__ == "__main__":
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    run()
