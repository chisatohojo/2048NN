"""Execute the registered six-pair study once its technical gate passes."""

import signal
import sys
import time

import psutil
import torch

from learning_2048.gen2.live_archive import pair
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase76_run import registration
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import encode, sha
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import evaluate, seal
from scripts.phase716_learning import policy
from scripts.phase717_config import STUDY, evaluation_seeds, read, registered, specs
from scripts.phase717_guard import ROOT, RUN, spent
from scripts.phase717_learning import Clock, train, weights
from scripts.phase717_technical import decoder, technical


class Budget:
    def __init__(self, plan, label):
        self.limits = plan["limits"]
        self.prior = spent(exclude=label)
        self.epoch = float((RUN / f"{label}.started").read_text())
        self.phase_epoch = read(ROOT / "session.json")["start_epoch"]
        self.stage = "technical"
        self.eval_reserve = 0.0
        self.interrupted = False
        self.last_disk = self.peak = 0
        self.process = psutil.Process()

    @property
    def research_seconds(self):
        return self.prior + time.time() - self.epoch

    @property
    def phase_seconds(self):
        return time.time() - self.phase_epoch

    def interrupt(self, *_):
        self.interrupted = True

    def __call__(self):
        duration = self.limits["study_soft_seconds"]
        if self.stage == "technical":
            duration = self.limits["technical_soft_seconds"]
        if self.stage == "training":
            duration -= self.eval_reserve
        if self.interrupted or self.research_seconds >= duration:
            raise StopRequested(f"Safe cutoff during {self.stage}")
        if self.phase_seconds >= self.limits["phase_soft_seconds"]:
            raise StopRequested("Whole-phase cutoff")
        self.peak = max(self.process.memory_info().rss, self.peak)
        if self.peak >= self.limits["rss_soft_bytes"]:
            raise StopRequested("Python RSS cutoff")
        if time.monotonic() - self.last_disk > 10:
            cap = self.limits["artifact_soft_bytes"]
            if self.stage != "evaluation":
                cap -= self.limits["evaluation_reserve_bytes"]
            if bytes_used(ROOT, RUN) >= cap:
                raise StopRequested("Artifact cutoff")
            self.last_disk = time.monotonic()


def study(plan, source, gate, budget):
    entries, training, conditions = [], {}, []
    budget.stage = "training"
    budget.eval_reserve = sum(gate["evaluation_seconds"].values()) + 75
    for index, spec in enumerate(specs(plan)):
        name, architecture = spec["id"], spec["architecture"]
        row = pair(STUDY / "training-index", index, 0)
        if row is None:
            receipt = train(STUDY / name, plan, spec, source, budget)
            row = {"id": name, "receipt": receipt}
            seal(STUDY / "training-index", index, row)
        require(
            row["id"] == name and row["receipt"]["status"] == "complete", "Training order differs"
        )
        training[name] = row["receipt"]
        raw, model = weights(STUDY, plan, spec, source)
        require(
            training[name]["final_sha256"] == model["sha256"]
            and training[name]["cpu_ns"] == model["training_cpu_ns"],
            "Selection seal differs",
        )
        conditions.append(
            (name, policy(architecture, decoder(architecture)(raw), 2), model["sha256"])
        )
        entries.append({"id": name, "sha256": model["sha256"], "cpu_ns": model["training_cpu_ns"]})
    seal(
        STUDY / "selected", 0, {"id": "phase717-selected", "source": source, "conditions": entries}
    )
    budget.stage = "evaluation"
    clock = Clock()
    evaluation = evaluate(
        STUDY / "evaluation",
        evaluation_seeds(plan),
        plan["step_cap"],
        conditions,
        budget,
        warm=True,
    )
    seal(
        STUDY / "final",
        0,
        {
            "id": "phase717-final",
            "source": source,
            "training": training,
            "evaluation": evaluation,
            "evaluation_segment": clock.read(),
            "research_seconds": budget.research_seconds,
            "peak_python_rss_bytes": budget.peak,
        },
    )


def main():
    [label] = sys.argv[1:]
    require(label.startswith("research-"), "Use phase717_guard with a research allocation")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, source = registered()
    require(read(ROOT / "protection-before.json")["unchanged"], "Old assets are not verified")
    require(read(ROOT.parent / "phase716" / "tests.json")["tests"] == 649, "Base tests differ")
    require(read(ROOT / "seed-audit.json")["overlap"] == 0, "Missing seed audit")
    require(
        read(ROOT / "research-targeted-resources.json")["returncode"] == 0, "Missing unit tests"
    )
    with exclusive_run(RUN / "study.lock"):
        if pair(STUDY / "final", 0, 0):
            return
        registration(RUN / "registration.json", {"source": source, "plan": sha(encode(plan))})
        budget = Budget(plan, label)
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        status = "error"
        try:
            path = ROOT / "technical-gate.json"
            if not path.exists():
                write_json(path, {**technical(plan, source, budget), "source": source})
            gate = read(path)
            require(gate["source"] == source, "Technical source changed")
            decision, forecast = (
                "PASS" if gate["passed"] else "HOLD",
                gate["forecast_research_seconds"],
            )
            print(f"Gate {decision}, total forecast {forecast:.2f} seconds", flush=True)
            if gate["passed"]:
                study(plan, source, gate, budget)
                status = "complete"
            else:
                require(not STUDY.exists(), "Formal work exists despite gate HOLD")
                status = "technical-only"
        except StopRequested as exc:
            status = str(exc)
            raise SystemExit(status) from exc
        finally:
            write_json(
                ROOT / f"segment-{time.time_ns()}.json",
                {
                    "status": status,
                    "source": source,
                    "research_seconds": budget.research_seconds,
                    "peak_python_rss_bytes": budget.peak,
                },
            )


if __name__ == "__main__":
    main()
