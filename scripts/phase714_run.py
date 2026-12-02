"""Run Phase 7.14 diagnosis, technical gate and conditional continuation."""

import signal
import time

import psutil
import torch

from learning_2048.afterstate.game import neural, unbinary
from learning_2048.afterstate.value import unpack
from learning_2048.gen2.live_archive import pair
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase76_run import registration
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import encode, sha
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import evaluate, seal
from scripts.phase713_learning import final_parameters
from scripts.phase714_config import ARTIFACTS, ROOT, RUN, condition, parent, read, registered
from scripts.phase714_learning import continue_training
from scripts.phase714_stages import benchmark, diagnostic, equivalence, project, validation


class Budget:
    def __init__(self, plan, epoch):
        self.limits = plan["limits"]
        self.epoch = epoch
        self.phase_epoch = read(ARTIFACTS / "session.json")["start_epoch"]
        self.stage = "tech"
        self.peak = self.last_disk = 0
        self.interrupted = False
        self.process = psutil.Process()

    @property
    def elapsed(self):
        return time.time() - self.epoch

    def interrupt(self, *_):
        self.interrupted = True

    def __call__(self):
        now = time.time()
        if self.interrupted or self.elapsed >= self.limits[f"{self.stage}_soft"]:
            raise StopRequested(f"Safe cumulative cutoff during {self.stage}")
        if now - self.phase_epoch >= self.limits["whole_soft"]:
            raise StopRequested("Whole-phase cutoff")
        self.peak = max(self.process.memory_info().rss, self.peak)
        if self.peak >= self.limits["rss_soft"]:
            raise StopRequested("Python RSS cutoff")
        if now - self.last_disk >= 10:
            size = bytes_used(ROOT, ARTIFACTS)
            capacity = self.limits["artifact_soft"]
            if self.stage != "evaluation":
                capacity -= self.limits["reserve_eval_bytes"]
            if size >= capacity:
                raise StopRequested("Artifact cutoff")
            self.last_disk = now


def study(plan, source, budget, parents):
    entries, profiles = [], {}
    for template, origin in parents:
        paired = []
        for depth in (1, 2):
            spec = condition(template, depth)
            name = spec["id"]
            dest = RUN / name
            saved = pair(dest / "profile", 0, 0)
            if saved is None:
                result = continue_training(dest, plan, spec, source, origin, budget)
                saved = {"id": f"{name}-profile", "result": result}
                seal(dest / "profile", 0, saved)
            profiles[name] = saved["result"]
            weights, fingerprint = final_parameters(RUN, plan, spec, source)
            entries.append((name, neural(weights, 2), fingerprint))
            paired.append(pair(dest / "origin", 0, 0)["learner_state_sha256"])
        require(
            paired[0] == paired[1] == sha(encode(origin["learner"])), "Continuation origins differ"
        )
        for d in ("1", "2"):
            meta = template["parents"][d]
            frozen = origin if d == "2" else parent(meta)
            weights = unpack(unbinary(frozen["learner"]["online"]))
            entries.append(
                (f"frozen-{d}-{template['pair']}", neural(weights, 2), meta["model_sha256"])
            )
    chosen = {name: fingerprint for name, _, fingerprint in entries}
    require(
        sum(row["games"] for row in profiles.values()) == 3000 and len(chosen) == 12,
        "Study incomplete",
    )
    control = {"source": source, "plan": sha(encode(plan)), "models": chosen}
    seal(RUN / "selected", 0, {"id": "frozen-selection", **control})
    budget.stage = "evaluation"
    budget()
    measured = evaluate(
        RUN / "evaluation", plan["evaluation_seeds"], plan["step_cap"], entries, budget
    )
    require(sum(row["games"] for row in measured.values()) == 2400, "Evaluation incomplete")
    seal(
        RUN / "final",
        0,
        {
            "id": "phase714-final",
            **control,
            "train": profiles,
            "evaluation": measured,
            "training_games": 3000,
            "evaluation_games": 2400,
        },
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, source = registered()
    require(read(ARTIFACTS / "protection-before.json")["unchanged"], "Preflight not verified")
    require(
        read(ARTIFACTS.parent / "phase713" / "tests.json")["tests"] == 638, "Baseline tests differ"
    )
    with exclusive_run(ROOT / "study.lock"):
        if pair(RUN / "final", 0, 0):
            return
        targeted = read(ARTIFACTS / "targeted-resources.json")
        require(targeted["returncode"] == 0, "Targeted tests did not pass")
        charged = targeted["seconds"]
        clock = registration(
            ROOT / "registration.json",
            {"source": source, "plan": sha(encode(plan)), "prior_technical_seconds": charged},
        )
        budget = Budget(plan, clock["epoch"] - charged)
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        status = "error"
        try:
            if not (ARTIFACTS / "diagnosis.json").exists():
                budget.stage = "diagnosis"
                budget()
                diagnostic(plan, budget)
            budget.stage = "tech"
            parents = [(template, parent(template["parents"]["2"])) for template in plan["pairs"]]
            gate = ARTIFACTS / "technical-gate.json"
            if not gate.exists():
                budget()
                proof = validation(plan, parents[0][1])
                proof.update(equivalence(plan, parents[0][1], parents[0][0], source, budget))
                measured = benchmark(plan, parents, budget)
                projection = project(plan, measured, budget)
                proof.update(projection)
                write_json(
                    gate,
                    {
                        **proof,
                        "source": source,
                        "measurements": measured,
                        "diagnosis_and_tech_seconds": budget.elapsed,
                        "peak_python_rss_bytes": budget.peak,
                    },
                )
                print("Technical gate:", projection, flush=True)
            require(read(gate)["source"] == source, "Gate source differs")
            if not read(gate)["passed"]:
                status = "HOLD"
                return
            budget.stage = "evaluation" if pair(RUN / "selected", 0, 0) else "train"
            budget()
            study(plan, source, budget, parents)
            status = "complete"
        except StopRequested as exc:
            status = str(exc)
            raise SystemExit(status) from exc
        finally:
            write_json(
                ARTIFACTS / f"segment-{time.time_ns()}.json",
                {
                    "status": status,
                    "cumulative_seconds": budget.elapsed,
                    "rss_bytes": budget.peak,
                },
            )


if __name__ == "__main__":
    main()
