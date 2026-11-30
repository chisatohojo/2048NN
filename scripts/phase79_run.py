"""Launch the registered continuation and eight-model independent evaluation."""

import json
import signal
import subprocess
import time
from pathlib import Path

import psutil

from learning_2048.gen2.evolution import Individual
from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import require
from scripts.phase71_trial import exclusive_run
from scripts.phase75_run import StopRequested, StudyProgress, evaluate, select_champion
from scripts.phase76_run import registration
from scripts.phase77_run import save_once, source_sha
from scripts.phase78_guard import bytes_used
from scripts.phase78_run import PARENT as FIRST_RUN
from scripts.phase78_run import RUN as PARENT
from scripts.phase78_run import load_plan as prior_plan
from scripts.phase78_run import parent_checkpoint as prior_checkpoint
from scripts.phase78_run import roots_at_end
from scripts.phase79_guard import ARTIFACTS, BASE, ROOT, phase_start
from scripts.phase79_train import FIRST, LAST, ContinuationTrainer
from scripts.phase613r_store import encode, sha, write_exclusive

RUN_ID = "phase79-evolution-b-900g"
PARENT_ID = PARENT.name
RUN = ROOT / "live" / RUN_ID
PLAN = Path("configs/phase79-plan.json")
GENERATIONS = (0, 99, 399, 499, 599, 699, 799, 899)


def seed_schedule_sha(plan):
    return sha(
        encode(
            {
                k: plan[k]
                for k in (
                    "generation_seeds",
                    "independent_seeds",
                    "technical_seeds",
                    "bootstrap_seed",
                )
            }
        )
    )


def load_plan():
    plan = json.loads(PLAN.read_bytes())
    batches = plan["generation_seeds"]
    seeds = [
        *(s for batch in batches for s in batch),
        *plan["independent_seeds"],
        *plan["technical_seeds"],
        plan["bootstrap_seed"],
    ]
    require(
        plan["schema_version"] == 1
        and plan["base_commit"] == BASE
        and plan["run_id"] == RUN_ID
        and plan["parent_id"] == PARENT_ID
        and plan["first_generation"] == FIRST
        and plan["last_generation"] == LAST
        and plan["comparison_generations"] == list(GENERATIONS)
        and plan["population_size"] == 32
        and plan["step_cap"] == 12000
        and plan["bootstrap_replicates"] == 20000
        and plan["video_seed_slot"] == 0
        and plan["engine"]
        == {"width": 1, "reference": True, "pacing_steps_per_second": 0, "numeric_threads": 1}
        and len(batches) == 400
        and all(len(batch) == 4 for batch in batches)
        and len(plan["independent_seeds"]) == 200
        and len(plan["technical_seeds"]) == 2
        and len(set(seeds)) == len(seeds) == 1803
        and all(type(seed) is int and seed >= 0 for seed in seeds),
        "Invalid continuation registration",
    )
    for name, checksum in plan["source_sha256"].items():
        require(source_sha(Path(name).read_bytes()) == checksum, f"Source SHA changed: {name}")
    return plan


def committed_plan():
    plan = load_plan()
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", PLAN.as_posix()], text=True
    ).strip()
    saved = subprocess.check_output(["git", "show", f"{commit}:{PLAN.as_posix()}"])
    require(json.loads(saved) == plan, "Working plan differs from its registration")
    for name, checksum in plan["source_sha256"].items():
        body = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        require(source_sha(body) == checksum, f"Source differs from registration: {name}")
    return plan, commit


def archive_for(generation, root=RUN):
    if 0 <= generation < 100:
        return FIRST_RUN
    if 100 <= generation < FIRST:
        return PARENT
    if FIRST <= generation <= LAST:
        return root
    raise KeyError("Unknown generation")


def historic_growth():
    path = Path("artifacts/phase78/growth.json")
    return json.loads(path.read_bytes())


def parent_checkpoint(plan):
    previous = prior_plan()
    prior_checkpoint(previous)
    state = pair(PARENT / "populations", FIRST - 1, 0)
    result = pair(PARENT / "results", FIRST - 1, 0)
    final = pair(PARENT / "final", 0, 0)
    frozen = pair(PARENT / "study-final", 0, 0)
    growth = historic_growth()
    anchor = json.loads(Path("artifacts/phase78/completion-audit.json").read_bytes())
    population = state["population"]
    report = result["report"]
    require(
        state["plan"] == final["plan"] == previous
        and state["generation"] == report["generation"] == final["last_generation"] == FIRST - 1
        and final["first_generation"] == 100
        and final["games"] == frozen["training_games"] == 51200
        and len(population) == len(report["assessments"]) == 32
        and {member["id"] for member in population}
        == {assessment["individual_id"] for assessment in report["assessments"]}
        and report["games"] == 128
        and not (PARENT / "populations" / "00500-00000.commit").exists()
        and final["last_rng"] == state["rng"]
        and final["last_population_sha256"] == sha(encode(population))
        and frozen == anchor["archive"]
        and final["equivalence_sha256"] == frozen["training_sha256"] == growth["training_sha256"]
        and growth["last_verified_generation"] == FIRST - 1
        and plan["parent_checkpoint"]
        == {
            "population_sha256": sha(encode(state)),
            "result_sha256": sha(encode(result)),
            "final_sha256": sha(encode(final)),
            "study_final_sha256": sha(encode(frozen)),
        },
        "Frozen Phase 7.8 checkpoint or generation boundary changed",
    )
    roots = roots_at_end(growth["ancestry"], population)
    require(roots == state["founders"], "Frozen founders differ from reconstructed ancestry")
    return state, result, roots


def champions(plan, root=RUN):
    people, infos = {}, []
    for g in plan["comparison_generations"]:
        source = archive_for(g, root)
        state = pair(source / "populations", g, 0)
        result = pair(source / "results", g, 0)
        chosen = select_champion(result["report"]["assessments"])
        [member] = [p for p in state["population"] if p["id"] == chosen["individual_id"]]
        people[g] = Individual.restore(member)
        infos.append(
            {
                "generation": g,
                "individual_id": member["id"],
                "sha256": member["sha256"],
                "run_id": source.name,
                "selection_fitness": chosen["fitness"],
            }
        )
    return {"schema_version": 1, "id": "selection-champions", "champions": infos}, people


class Budget:
    def __init__(self, epoch, start, limits):
        self.epoch, self.start, self.limits = epoch, start, limits
        self.process = psutil.Process()
        self.interrupted = False
        self.training = True
        self.last_checked = 0
        self.peak = 0

    def interrupt(self, *_args):
        self.interrupted = True

    def __call__(self):
        now = time.time()
        stage = "training_soft_seconds" if self.training else "study_soft_seconds"
        if self.interrupted:
            raise StopRequested("Interrupt requested")
        if now - self.epoch >= self.limits[stage]:
            raise StopRequested("Cumulative limit for current stage")
        if now - self.start >= 6900:
            raise StopRequested("Whole-phase time limit")
        self.peak = max(self.peak, self.process.memory_info().rss)
        if self.peak >= self.limits["soft_rss_bytes"]:
            raise StopRequested("Python RSS limit")
        if now - self.last_checked >= 15:
            if bytes_used(ROOT, ARTIFACTS) >= self.limits["soft_bytes"]:
                raise StopRequested("New artifact size limit")
            self.last_checked = now


def run():
    plan, commit = committed_plan()
    parent = parent_checkpoint(plan)
    proof = json.loads((ARTIFACTS / "parent-audit.json").read_bytes())
    protect = json.loads((ARTIFACTS / "protection-before.json").read_bytes())
    seeds = json.loads((ARTIFACTS / "seed-audit.json").read_bytes())
    require(
        proof["registered_source_commit"] == commit
        and proof["uninterrupted_equals_resumed"]
        and proof["checkpoint_hashes"] == plan["parent_checkpoint"]
        and protect["unchanged"]
        and not seeds["overlap"]
        and seeds["seed_schedule_sha256"] == seed_schedule_sha(plan),
        "Input audits incomplete",
    )
    require(RUN.resolve() == RUN.absolute(), "Unexpected continuation path")
    RUN.mkdir(parents=True, exist_ok=True)
    with exclusive_run(ROOT / "study.lock"):
        if pair(RUN / "study-final", 0, 0) is not None:
            print("Study already complete", flush=True)
            return
        started = phase_start()
        identity = {"source_commit": commit, "plan_sha256": sha(encode(plan))}
        confidence = registration(ROOT / "registration.json", identity)
        budget = Budget(confidence["epoch"], started, plan["limits"])
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        trainer = ContinuationTrainer(RUN, plan, StudyProgress(RUN_ID, 32, 1), budget, parent)
        eval_metrics = dict.fromkeys(trainer.metrics, 0)
        profile = {"training_seconds": 0, "evaluation_seconds": 0}
        outcome = "error"
        try:
            train_final = pair(RUN / "final", 0, 0)
            if train_final is None:
                timer = time.perf_counter()
                try:
                    train_final = trainer.run()
                finally:
                    profile["training_seconds"] = time.perf_counter() - timer
            require(
                train_final["first_generation"] == FIRST
                and train_final["last_generation"] == LAST
                and train_final["games"] == 51200
                and train_final["plan"] == plan,
                "Continuation is incomplete",
            )
            budget.training = False
            budget()
            selected, people = champions(plan)
            save_once(RUN / "champions", selected)
            timer = time.perf_counter()
            try:
                digest = evaluate(RUN, plan, selected, people, eval_metrics, budget)
            finally:
                profile["evaluation_seconds"] = time.perf_counter() - timer
            budget()
            save_once(
                RUN / "study-final",
                {
                    "id": "study-final",
                    "schema_version": 1,
                    **identity,
                    "run_id": RUN_ID,
                    "parent_id": PARENT_ID,
                    "parent_checkpoint": plan["parent_checkpoint"],
                    "first_generation": FIRST,
                    "last_generation": LAST,
                    "training_games": train_final["games"],
                    "independent_games": 1600,
                    "training_sha256": train_final["equivalence_sha256"],
                    "independent_sha256": digest,
                    "champions_sha256": sha(encode(selected)),
                },
            )
            outcome = "complete"
        except StopRequested as error:
            outcome = str(error)
            raise SystemExit(outcome) from error
        finally:
            write_exclusive(
                ROOT / f"segment-{time.time_ns()}.json",
                encode(
                    {
                        **profile,
                        "status": outcome,
                        "epoch_elapsed_seconds": time.time() - budget.epoch,
                        "python_sampled_peak_rss": budget.peak,
                        "training": trainer.metrics,
                        "independent": eval_metrics,
                    }
                ),
            )


if __name__ == "__main__":
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    run()
