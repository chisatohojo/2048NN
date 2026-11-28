"""Run the preregistered Phase 7.5 study with one persistent time budget."""

import hashlib
import json
import signal
import subprocess
import time
from pathlib import Path

import psutil

from learning_2048.gen2.evolution import Individual, new_rng
from learning_2048.gen2.game import play
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.replay import require
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase71_trial import exclusive_run
from scripts.phase74_live import load_plan as load_sweep_plan
from scripts.phase74_train import SweepTrainer, TimedStore
from scripts.phase613r_store import Store, encode, sha, write_exclusive

BASE = "ebcc84620bd912c930e586586d4a34d6d04b8098"
RUN_ID = "phase75-evolution-100g"
RUN = Path("runs/phase75/live") / RUN_ID
PLAN = Path("configs/phase75-plan.json")
ARTIFACTS = Path("artifacts/phase75")
GENERATIONS = (0, 24, 49, 74, 99)


def load_plan():
    plan = load_sweep_plan(PLAN)
    independent = plan["independent_seeds"]
    registered = [
        plan["evolution_seed"],
        plan["bootstrap_seed"],
        *independent,
        *(seed for batch in plan["generation_seeds"] for seed in batch),
    ]
    require(
        plan["base_commit"] == BASE
        and plan["run_id"] == RUN_ID
        and len(plan["generation_seeds"]) == 100
        and plan["comparison_generations"] == list(GENERATIONS)
        and len(independent) == 200
        and all(type(seed) is int and 2**108 <= seed < 2**109 for seed in registered)
        and len(set(registered)) == 602
        and plan["initialization_draws"]
        == new_rng(plan["evolution_seed"]).bit_generator.random_raw(32).tolist(),
        "Invalid Phase 7.5 registration",
    )
    return plan


def select_champion(assessments):
    return min(assessments, key=lambda row: (-row["fitness"], row["individual_id"]))


def champions(root, plan, *, register=False):
    """Verify the champions against the selection records alone."""
    rows, people = [], {}
    for g in plan["comparison_generations"]:
        state = pair(root / "populations", g, 0)
        result = pair(root / "results", g, 0)
        require(state["generation"] == g and state["plan"] == plan, "Wrong population")
        winner = select_champion(result["report"]["assessments"])
        [record] = [p for p in state["population"] if p["id"] == winner["individual_id"]]
        person = Individual.restore(record)
        people[g] = person
        rows.append(
            {
                "generation": g,
                "individual_id": person.id,
                "sha256": record["sha256"],
                "selection_fitness": winner["fitness"],
            }
        )
    selection = {
        "id": "selection-champions",
        "schema_version": 1,
        "rule": "highest selection fitness; ascending individual ID breaks ties",
        "champions": rows,
    }
    saved = pair(root / "champions", 0, 0)
    if saved is None and register:
        Store(root / "champions").save(0, 0, selection)
    else:
        require(selection == saved, "Frozen selection mismatch")
    return selection, people


def evaluation_id(g, slot):
    return f"g{g:03d}-eval{slot:05d}"


def check_evaluation(row, info, slot, seed):
    g = info["generation"]
    game = row["game"]
    require(
        row["schema_version"] == game["schema_version"] == 1
        and row["id"] == evaluation_id(g, slot)
        and row["seed_role"] == "independent"
        and row["genome_sha256"] == info["sha256"]
        and game["generation"] == g
        and game["individual_id"] == info["individual_id"]
        and game["seed"] == seed,
        "Evaluation record identity mismatch",
    )


def evaluate(root, plan, selection, people, metrics, guard):
    evaluation = root / "independent"
    evaluation.mkdir(exist_ok=True)
    expected = {f"{g:05d}" for g in people}
    require(
        all(folder.is_dir() and folder.name in expected for folder in evaluation.iterdir()),
        "Unknown independent evaluation shard",
    )
    digest = hashlib.sha256()
    seeds = plan["independent_seeds"]
    for info in selection["champions"]:
        g = info["generation"]
        folder = f"{g:05d}"
        keys = layout(evaluation, folder)
        require(
            keys == [(g, slot) for slot in range(len(keys))] and len(keys) <= len(seeds),
            "Evaluation checkpoint gap",
        )
        store = TimedStore(evaluation / folder, metrics)
        for slot, seed in enumerate(seeds):
            guard()
            if slot < len(keys):
                row = pair(store.root, g, slot)
            else:
                game, timing = play(people[g], seed, plan["step_cap"])
                row = {
                    "schema_version": 1,
                    "id": evaluation_id(g, slot),
                    "seed_role": "independent",
                    "genome_sha256": info["sha256"],
                    "game": game,
                    "timing": timing,
                }
                check_evaluation(row, info, slot, seed)
                store.save(g, slot, row)
                metrics["game_compute_ns"] += timing["game_ns"]
                metrics["inference_ns"] += timing["inference_ns"]
            check_evaluation(row, info, slot, seed)
            digest.update(encode(row["game"]))
        print(f"independent g={g} games={len(seeds)}", flush=True)
    return digest.hexdigest()


class StopRequested(Exception):
    pass


class Budget:
    def __init__(self, root, epoch, limits):
        self.root = root
        self.epoch = epoch
        self.limits = limits
        self.process = psutil.Process()
        self.peak_rss = self.size = 0
        self.last_scan = 0
        self.interrupted = False

    def interrupt(self, *_):
        self.interrupted = True

    def __call__(self):
        if self.interrupted:
            raise StopRequested("Interrupt requested")
        if time.time() - self.epoch >= self.limits["soft_seconds"]:
            raise StopRequested("Cumulative train and independent-evaluation time limit")
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
        if self.peak_rss >= self.limits["soft_rss_bytes"]:
            raise StopRequested("Python RSS limit")
        if time.monotonic() - self.last_scan >= 15:
            self.size = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
            self.last_scan = time.monotonic()
        if self.size >= self.limits["soft_bytes"]:
            raise StopRequested("Run storage limit")


class StudyProgress(SweepLive):
    def emit(self, event_type, *, update=None, **fields):
        super().emit(event_type, update=update, **fields)
        if event_type == "generation_summary":
            report = update["transition"]
            print(
                f"g={report['generation']:02d} complete={update['completed_generations']} "
                f"mean={report['mean_score']:.2f} best={report['best_score']} "
                f"accumulated_s={update['elapsed']:.2f}",
                flush=True,
            )


def committed_plan():
    plan = load_plan()
    source_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", PLAN.as_posix()], text=True
    ).strip()
    raw = subprocess.check_output(["git", "show", f"{source_commit}:{PLAN.as_posix()}"])
    require(json.loads(raw) == plan, "Working plan differs from its local preregistration")
    for name, digest in plan["source_sha256"].items():
        data = subprocess.check_output(["git", "show", f"{source_commit}:{name}"])
        require(sha(data.replace(b"\r\n", b"\n")) == digest, f"Unregistered source: {name}")
    return plan, source_commit


def run():
    plan, commit = committed_plan()
    require((ARTIFACTS / "protection-before.json").exists(), "Missing initial protection audit")
    require((ARTIFACTS / "seed-audit.json").exists(), "Missing prior seed audit")
    require(RUN.resolve() == RUN.absolute(), "Run path redirects outside study")
    RUN.mkdir(parents=True, exist_ok=True)
    with exclusive_run(RUN / "run.lock"):
        registration = RUN / "registration.json"
        identity = {"source_commit": commit, "plan_sha256": sha(encode(plan)), "run_id": RUN_ID}
        if not registration.exists():
            write_exclusive(registration, encode({**identity, "epoch": time.time()}))
        saved = json.loads(registration.read_bytes())
        require(all(saved[k] == v for k, v in identity.items()), "Run identity changed")
        if pair(RUN / "study-final", 0, 0) is not None:
            print("Study already complete", flush=True)
            return
        budget = Budget(RUN, saved["epoch"], plan["limits"])
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        progress = StudyProgress(RUN_ID, 32, 1)
        trainer = SweepTrainer(RUN, plan, progress, budget, 1, reference=True)
        eval_metrics = dict.fromkeys(trainer.metrics, 0)
        eval_seconds = 0
        started = time.perf_counter()
        train_seconds = 0
        reason = "error"
        try:
            budget()
            if pair(RUN / "final", 0, 0) is None:
                try:
                    trainer.run()
                finally:
                    train_seconds = time.perf_counter() - started
            final = pair(RUN / "final", 0, 0)
            require(
                (final["generations"], final["games"], final["plan"]) == (100, 12800, plan),
                "Incomplete training checkpoint",
            )
            budget()
            selection, people = champions(RUN, plan, register=True)
            eval_start = time.perf_counter()
            try:
                digest = evaluate(RUN, plan, selection, people, eval_metrics, budget)
            finally:
                eval_seconds = time.perf_counter() - eval_start
            budget()
            Store(RUN / "study-final").save(
                0,
                0,
                {
                    "id": "study-final",
                    "schema_version": 1,
                    **identity,
                    "training_games": final["games"],
                    "training_sha256": final["equivalence_sha256"],
                    "independent_games": 1000,
                    "independent_sha256": digest,
                    "champions_sha256": sha(encode(selection)),
                },
            )
            reason = "complete"
        except StopRequested as error:
            reason = str(error)
            raise SystemExit(reason) from error
        finally:
            name = f"segment-{time.time_ns()}.json"
            write_exclusive(
                RUN / name,
                encode(
                    {
                        "status": reason,
                        "train_seconds": train_seconds,
                        "independent_seconds": eval_seconds,
                        "epoch_elapsed_seconds": time.time() - saved["epoch"],
                        "python_sampled_peak_rss": budget.peak_rss,
                        "training": trainer.metrics,
                        "independent": eval_metrics,
                    }
                ),
            )


if __name__ == "__main__":
    psutil.Process().cpu_affinity(psutil.Process().cpu_affinity()[:2])
    run()
