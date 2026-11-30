"""Scale the frozen afterstate learner and evaluate fixed milestone weights."""

import argparse
import json
import signal
import time
from pathlib import Path

import psutil
import torch

from learning_2048.afterstate.game import neural, unbinary
from learning_2048.afterstate.value import unpack
from learning_2048.gen2.live_archive import pair
from scripts.phase71_trial import exclusive_run
from scripts.phase76_run import registration
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import encode, sha, write_exclusive
from scripts.phase710_config import StopRequested, controls, frozen, require, source_sha
from scripts.phase710_config import certified_sources as previous_source
from scripts.phase710_config import load_plan as previous_plan
from scripts.phase710_experiment import (
    checkpoint_identity,
    checkpoint_rows,
    evaluate,
    model_record,
    seal,
    train,
)

BASE = "55f70d016711ae81fcfdc24bc2d227e361083ee8"
ROOT = Path("runs/phase711")
ARTIFACTS = Path("artifacts/phase711")
RUN = ROOT / "phase711-neural-scale"
PLAN = Path("configs/phase711-plan.json")
SOURCE_LOCK = Path("configs/phase711-source.json")


def read(name):
    return json.loads((ARTIFACTS / f"{name}.json").read_bytes())


def registered():
    before = previous_plan()
    plan, _ = frozen(PLAN)
    fields = (
        "network",
        "parameters",
        "reward_scale",
        "step_cap",
        "epsilon",
        "learning_rate",
        "batch",
        "capacity",
        "warmup",
        "update_every",
        "sync_every",
        "checkpoint_games",
        "potential_bound",
        "gradient_bound",
        "ga",
        "first_generation_controls",
    )
    require(all(plan[k] == before[k] for k in fields), "Frozen settings changed")
    require(
        plan["baseline"] == BASE
        and previous_source(before) == plan["phase710_source"]
        and [len(s["game_seeds"]) for s in plan["lineages"]] == [5000] * 3
        and len(plan["evaluation_seeds"]) == 200
        and plan["milestones"] == list(range(1000, 5001, 1000))
        and plan["evaluation_milestones"] == [1000, 5000],
        "Invalid scale experiment registration",
    )
    bundle, source = frozen(SOURCE_LOCK)
    require(bundle["plan_sha256"] == sha(encode(plan)), "Registered plan differs")
    for name, digest in bundle["source_sha256"].items():
        require(source_sha(Path(name)) == digest, f"Registered source changed: {name}")
    return plan, source


def projection(plan, source):
    old = json.loads(Path("artifacts/phase710/results.json").read_bytes())
    profile = old["profiles"][0]
    factor = plan["projection"]
    step_seconds = max(r["seconds"] / r["steps"] for r in profile["train"].values())
    tail = max(
        sum(b["game_metrics"]["steps"] for b in t["blocks"][-4:]) / 100 for t in old["training"]
    )
    training = 15000 * step_seconds * tail * factor["training_factor"] + factor["train_reserve"]
    frozen_time = sum(
        r["seconds"]
        for k, r in profile["evaluation"].items()
        if k.startswith("legacy") or k == "ga-899"
    )
    neural_time = sum(r["seconds"] for k, r in profile["evaluation"].items() if "-final-" in k)
    evaluation = (
        frozen_time + 2 * neural_time * factor["evaluation_factor"] + factor["eval_reserve"]
    )
    old_size = json.loads(Path("artifacts/phase710/completion-audit.json").read_bytes())
    disk = int(old_size["artifacts_bytes_at_audit"] * factor["disk_factor"])
    passed = (
        training <= factor["training_max_seconds"]
        and evaluation <= factor["evaluation_max_seconds"]
        and training + evaluation <= factor["total_max_seconds"]
        and disk < plan["limits"]["artifact_soft"]
    )
    write_exclusive(
        ARTIFACTS / "gate.json",
        encode(
            {
                "passed": passed,
                "source": source,
                "historical_tail_moves": tail,
                "training_seconds": training,
                "evaluation_seconds": evaluation,
                "estimated_bytes": disk,
                "training_reserve": factor["train_reserve"],
                "eval_reserve": factor["eval_reserve"],
            }
        ),
    )


class Budget:
    def __init__(self, plan, epoch):
        self.limits, self.epoch = plan["limits"], epoch
        self.phase = read("session")["start_epoch"]
        self.process = psutil.Process()
        self.peak = self.last_size = 0
        self.stage = "train"
        self.interrupted = False

    def interrupt(self, *_):
        self.interrupted = True

    @property
    def elapsed(self):
        return time.time() - self.epoch

    def __call__(self):
        now = time.time()
        if self.interrupted or self.elapsed >= self.limits[f"{self.stage}_soft"]:
            raise StopRequested(f"Safe stop during {self.stage}")
        if now - self.phase >= self.limits["whole_soft"]:
            raise StopRequested("Whole phase limit")
        self.peak = max(self.peak, self.process.memory_info().rss)
        if self.peak >= self.limits["rss_soft"]:
            raise StopRequested("Python RSS limit")
        if now - self.last_size >= 10:
            capacity = self.limits["artifact_soft"]
            if self.stage == "train":
                capacity -= 160_000_000
            if bytes_used(ROOT, ARTIFACTS) >= capacity:
                raise StopRequested("Artifact size limit")
            self.last_size = now


def export_milestones(plan, spec, source):
    name = spec["id"]
    root = RUN / name
    identity = checkpoint_identity(plan, spec, source)
    initial = pair(root / "models", 0, 0)
    seal(root / "milestones", 0, initial)
    found = set()
    for ref, row in checkpoint_rows(root, identity):
        count = row["complete_games"]
        if count in plan["milestones"] and row["active"] is None and count not in found:
            raw = unbinary(row["learner"]["online"])
            unpack(raw)
            snapshot = model_record(raw, name, str(count), identity)
            seal(
                root / "milestones",
                count,
                {
                    **snapshot,
                    "checkpoint_sha256": ref["sha256"],
                    "steps": row["learner"]["steps"],
                },
            )
            found.add(count)
    require(found == set(plan["milestones"]), "Missing milestone")


def conditions(plan):
    for spec in plan["lineages"]:
        name = spec["id"]
        for count in plan["evaluation_milestones"]:
            row = pair(RUN / name / "milestones", count, 0)
            raw = unbinary(row["weights"])
            require(sha(raw) == row["sha256"], "Milestone weights differ")
            for depth in (1, 2):
                yield f"{name}-{count}-{depth}", neural(unpack(raw), depth), row["sha256"]
    yield from controls(plan)


def run(plan, source):
    gate = read("gate")
    require(gate["passed"] and gate["source"] == source, "Projection gate withheld training")
    require(
        read("protection-before")["unchanged"] and read("full-tests")["tests"] == 628,
        "Baseline gate incomplete",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    require(RUN.resolve() == RUN.absolute(), "Invalid experiment destination")
    with exclusive_run(ROOT / "study.lock"):
        if pair(RUN / "final", 0, 0) is not None:
            return
        identity = {"source": source, "plan": sha(encode(plan))}
        clock = registration(ROOT / "registration.json", identity)
        budget = Budget(plan, clock["epoch"])
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        records, tested = {}, {}
        status = "error"
        try:
            for spec in plan["lineages"]:
                name = spec["id"]
                records[name] = train(RUN / name, plan, spec, source, budget)
                export_milestones(plan, spec, source)
            budget.stage = "evaluation"
            budget()
            entries = list(conditions(plan))
            models = {name: digest for name, _, digest in entries}
            require(
                len(models) == 18 and sum(v["games"] for v in records.values()) == 15000,
                "Training or model selection incomplete",
            )
            seal(RUN / "selected", 0, {"id": "selection-frozen", "models": models, **identity})
            tested = evaluate(
                RUN / "evaluation", plan["evaluation_seeds"], plan["step_cap"], entries, budget
            )
            budget()
            require(sum(v["games"] for v in tested.values()) == 3600, "Evaluation incomplete")
            seal(
                RUN / "final",
                0,
                {
                    "id": "study-final",
                    **identity,
                    "models": models,
                    "train_games": 15000,
                    "evaluation_games": 3600,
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
                        "elapsed_seconds": budget.elapsed,
                        "peak_python_rss_sample": budget.peak,
                        "train": records,
                        "evaluation": tested,
                    }
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "study"))
    args = parser.parse_args()
    plan, source = registered()
    if args.stage == "gate":
        projection(plan, source)
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(plan, source)


if __name__ == "__main__":
    main()
