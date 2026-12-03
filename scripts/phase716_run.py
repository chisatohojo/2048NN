"""Run the fixed architecture comparison only after all registered gates pass."""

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
from scripts.phase716_config import STUDY, evaluation_seeds, read, registered, specs
from scripts.phase716_guard import ROOT, RUN, spent
from scripts.phase716_learning import final_parameters, policy, train
from scripts.phase716_technical import technical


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
        limit = self.limits["research_soft_seconds"]
        if self.stage == "technical":
            limit = self.limits["technical_seconds"]
        if self.stage == "training":
            limit -= self.eval_reserve
        if self.interrupted or self.research_seconds >= limit:
            raise StopRequested(f"Safe cutoff during {self.stage}")
        if self.phase_seconds >= self.limits["phase_soft_seconds"]:
            raise StopRequested("Whole-phase cutoff")
        self.peak = max(self.process.memory_info().rss, self.peak)
        if self.peak >= self.limits["rss_soft_bytes"]:
            raise StopRequested("Python RSS cutoff")
        if time.monotonic() - self.last_disk > 10:
            size_limit = self.limits["artifact_soft_bytes"]
            if self.stage != "evaluation":
                size_limit -= self.limits["evaluation_reserve_bytes"]
            if bytes_used(ROOT, RUN) >= size_limit:
                raise StopRequested("Artifact cutoff")
            self.last_disk = time.monotonic()


def study(plan, source, gate, budget):
    frozen = []
    training, previous = {}, []
    budget.stage = "training"
    budget.eval_reserve = sum(gate["evaluation_seconds"].values()) + 75
    lineages = list(specs(plan))
    for index, spec in enumerate(lineages):
        name = spec["id"]
        saved = pair(STUDY / "training-index", index, 0)
        if saved is None:
            summary = train(STUDY / name, plan, spec, source, budget)
            seal(STUDY / "training-index", index, {"id": name, **summary})
        else:
            previous.append(name)
            require(
                saved["id"] == name and saved["games"] == plan["training_games"],
                "Invalid training inventory",
            )
            summary = saved
        training[name] = summary
        params, hash_ = final_parameters(STUDY, plan, spec, source)
        require(hash_ == summary["final_sha256"], "Sealed training hash differs")
        for depth in (1, 2):
            label = f"{name}-neural{depth}"
            frozen.append((label, policy(spec["architecture"], params, depth), hash_))
    seal(
        STUDY / "selected",
        0,
        {
            "id": "phase716-selected",
            "source": source,
            "conditions": [{"id": name, "sha256": hash_} for name, _, hash_ in frozen],
        },
    )
    budget.stage = "evaluation"
    evaluation = evaluate(
        STUDY / "evaluation", evaluation_seeds(plan), plan["step_cap"], frozen, budget, warm=True
    )
    seal(
        STUDY / "final",
        0,
        {
            "id": "phase716-final",
            "source": source,
            "training": training,
            "evaluation": evaluation,
            "already_sealed_training": previous,
            "research_seconds": budget.research_seconds,
            "peak_python_rss_bytes": budget.peak,
        },
    )


def main():
    label, *args = sys.argv[1:]
    require(
        label.startswith("research-") and not args, "Run with an allocation from phase716_guard"
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, source = registered()
    require(read(ROOT / "protection-before.json")["unchanged"], "Preflight not verified")
    require(read(ROOT / "seed-audit.json")["overlap"] == 0, "Seed audit not verified")
    require(read(ROOT.parent / "phase715" / "tests.json")["tests"] == 644, "Baseline tests differ")
    require(
        read(ROOT / "research-targeted-resources.json")["returncode"] == 0, "Technical tests failed"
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
                gate = technical(plan, source, budget)
                write_json(path, {**gate, "source": source, "unit_tests": 5})
            gate = read(path)
            require(gate["source"] == source, "Gate implementation changed")
            decision = "PASS" if gate["passed"] else "HOLD"
            forecast = gate["forecast_research_seconds"]
            print(f"Gate {decision}, forecast {forecast:.2f}s", flush=True)
            if gate["passed"]:
                study(plan, source, gate, budget)
                status = "complete"
            else:
                require(not STUDY.exists(), "Formal study exists despite HOLD")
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
