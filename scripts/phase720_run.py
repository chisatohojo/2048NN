"""Registered compatibility, training-only resource gate and fixed-count learning."""

import signal
import sys
from statistics import mean

import psutil
import torch

from learning_2048.afterstate.local_fast import IMPLEMENTATION
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from scripts import phase717_learning as old
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import seal
from scripts.phase716_technical import check_exact, samples
from scripts.phase717_technical import clock_check
from scripts.phase719_learning import FastLocalLearner
from scripts.phase720_config import ROOT, RUN, STUDY, read, registered, seed_audit, specs
from scripts.phase720_guard import phase_seconds, research_seconds
from scripts.phase720_learning import fixed_learner, train


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class Budget:
    def __init__(self, plan, *, technical=False, gate=None):
        self.plan, self.technical, self.gate = plan, technical, gate
        self.interrupted = False
        self.peak = 0

    def interrupt(self, *_args):
        self.interrupted = True

    def __call__(self):
        limits = self.plan["limits"]
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        maximum = (
            self.plan["technical_max_seconds"]
            if self.technical
            else limits["research_safe_seconds"]
        )
        deadline = limits["phase_safe_seconds"]
        if self.gate:
            deadline = min(deadline, 6900 - self.gate["postflight_hash_seconds"] - 900)
        if (
            self.interrupted
            or research_seconds() >= maximum
            or phase_seconds() >= deadline
            or self.peak >= limits["rss_safe_bytes"]
        ):
            raise StopRequested("Phase 7.20 safe checkpoint stop")


def technical(plan, source):
    spec = next(specs(plan, technical=True))
    plan = {**plan, "save_games": plan["technical_save_games"]}
    guard = Budget(plan, technical=True)
    calibration = clock_check()
    root = RUN / "technical"
    old_root, full_root, split_root = (
        root / n / spec["id"] for n in ("old", "continuous", "split")
    )
    with fixed_learner():
        before = old.train(old_root, plan, spec, source, guard)
    full = train(full_root, plan, spec, source, guard)

    def pause(slot, game, _clock):
        if [slot, len(game.tape)] == plan["technical_interrupt"]:
            raise StopRequested("Phase 7.20 controlled pause")

    if pair(split_root / "clock-end", 0, 0) is None:
        try:
            train(split_root, plan, spec, source, guard, hook=pause)
        except StopRequested as exc:
            require(str(exc) == "Phase 7.20 controlled pause", "Unexpected technical pause")
        else:
            raise RuntimeError("Pause boundary not reached")
    resumed = train(split_root, plan, spec, source, guard)
    data = [samples(root / n, plan, spec, source) for n in ("old", "continuous", "split")]
    check_exact(data[0], data[1])
    check_exact(data[1], data[2])
    end = pair(split_root / "clock-end", 0, 0)
    start = pair(split_root / "clock-start", 1, 0)
    require(
        end["cpu_ns"] == start["cpu_base_ns"] and end["wall_ns"] == start["wall_base_ns"],
        "Confirmed clocks were not carried",
    )
    final = list(Store(full_root / "checkpoints").iter_records())[-1][1]
    restored = FastLocalLearner(spec, plan)
    restored.restore(final["learner"])
    require(
        checksum(restored.online.weights()) == full["final_sha256"] == resumed["final_sha256"],
        "Final complete checkpoint does not restore",
    )
    require(
        final["implementation"] == IMPLEMENTATION
        and final["next_game_seed"] == spec["game_seed_start"] + 24,
        "Continuation metadata differs",
    )
    require(len(data[1][1]) > 0, "Technical run did not exercise updates")
    write_json(
        ROOT / "technical.json",
        {
            "source": source,
            "implementation": IMPLEMENTATION,
            "bitwise_learner_and_game_match": True,
            "technical_games": 72,
            "updates_each": len(data[1][1]),
            "clock_carried_exactly": True,
            "old": before,
            "continuous": full,
            "resumed": resumed,
            "complete_checkpoint_restored": True,
            "all_72_replayed": True,
            "clock_calibration": calibration,
            "peak_rss_bytes": guard.peak,
        },
    )
    print(f"Technical: 72 replays, {len(data[1][1])} updates each, exact match", flush=True)


def projection(
    plan, history, previous_ratio, *, technical_seconds, elapsed, preflight, peak, current_bytes
):
    p = plan["projection"]
    fits = [r for r in history["training"].values() if r["architecture"] == "local"]
    games = sum(r["games"] for r in fits)
    steps = sum(r["steps"] for r in fits)
    wall = sum(r["wall_seconds"] for r in fits)
    cpu = sum(r["cpu_seconds"] for r in fits)
    blocks = [
        [b for b in r["game_blocks"] if b["games"] == 100][-p["late_complete_blocks_per_lineage"] :]
        for r in fits
    ]
    require(
        len(fits) == 6 and all(len(b) == 3 for b in blocks), "Training forecast history incomplete"
    )
    late = mean(b["mean_moves"] for group in blocks for b in group)
    moves = p["move_growth_factor"] * (3000 * steps / games + 6000 * late)
    ratio = max(1.0, previous_ratio)
    training = moves * wall / steps * p["time_overhead_factor"] * ratio
    training_cpu = moves * cpu / steps * p["time_overhead_factor"] * ratio
    fixed = p["diagnostics_milestones_seconds"] + p["replay_seconds"] + p["safe_stop_seconds"]
    research = technical_seconds + training + fixed
    post = preflight * p["postflight_factor"]
    whole = elapsed + training + fixed + post + p["test_build_view_final_audit_seconds"]
    artifact = current_bytes + p["artifact_margin"] * (
        9000 * sum(r["bytes"] for r in fits) / games + 12 * 18705 * 4 + p["artifact_audit_bytes"]
    )
    limits = plan["limits"]
    conditions = {
        "research_forecast": research <= 1750,
        "phase_forecast": whole <= 6900,
        "rss": peak <= limits["python_rss_bytes"],
        "artifact_forecast": artifact <= limits["artifact_bytes"],
    }
    return {
        "passed": all(conditions.values()),
        "conditions": conditions,
        "training_seconds": training,
        "training_cpu_seconds": training_cpu,
        "training_moves": round(moves),
        "gradient_updates_approx": round(moves / plan["update_every"]),
        "late_mean_moves": late,
        "research_forecast_seconds": research,
        "phase_forecast_seconds": whole,
        "technical_seconds": technical_seconds,
        "diagnostics_milestones_seconds": p["diagnostics_milestones_seconds"],
        "replay_seconds": p["replay_seconds"],
        "safe_stop_seconds": p["safe_stop_seconds"],
        "postflight_hash_seconds": post,
        "final_audit_reserve_seconds": p["test_build_view_final_audit_seconds"],
        "artifact_forecast_bytes": round(artifact),
        "peak_python_rss_bytes": peak,
        "source_games": games,
        "source_steps": steps,
        "source_wall_seconds": wall,
        "source_cpu_seconds": cpu,
        "training_ratio_used": ratio,
        "formal_training_games": 9000,
        "independent_evaluation_games": 0,
    }


def gate(plan, source):
    proof = read(ROOT / "technical.json")
    require(
        proof["bitwise_learner_and_game_match"] and proof["source"] == source,
        "Missing technical proof",
    )
    require(read(ROOT / "protection-before.json")["unchanged"], "Missing full preflight")
    result = projection(
        plan,
        read("artifacts/phase717/results.json"),
        read("artifacts/phase719/technical.json")["training_ratio"],
        technical_seconds=research_seconds(),
        elapsed=phase_seconds(),
        preflight=read(ROOT / "protection-before-resources.json")["seconds"],
        peak=proof["peak_rss_bytes"],
        current_bytes=bytes_used(ROOT, RUN),
    )
    write_json(ROOT / "budget-gate.json", {**result, "source": source})
    print(
        f"Gate {'PASS' if result['passed'] else 'HOLD'}: "
        f"research={result['research_forecast_seconds']:.2f}s; "
        f"phase={result['phase_forecast_seconds']:.2f}s",
        flush=True,
    )


def study(plan, source):
    result = read(ROOT / "budget-gate.json")
    require(result["passed"] and result["source"] == source, "Formal training gate not passed")
    require(read(ROOT / "seed-audit.json")["overlap"] == 0, "Missing seed audit")
    require(
        read(ROOT / "tests.json")["baseline"] == 661, "Missing baseline regression verification"
    )
    guard = Budget(plan, gate=result)
    signal.signal(signal.SIGINT, guard.interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, guard.interrupt)
    with exclusive_run(RUN / "study.lock"):
        for index, spec in enumerate(specs(plan)):
            previous = pair(STUDY / "training-index", index, 0)
            if previous:
                require(previous["receipt"]["status"] == "complete", "Incomplete sealed lineage")
                continue
            receipt = train(STUDY / spec["id"], plan, spec, source, guard)
            seal(STUDY / "training-index", index, {"id": spec["id"], "receipt": receipt})
        seal(
            STUDY / "final",
            0,
            {
                "id": "phase720-training-complete",
                "source": source,
                "games": 9000,
                "independent_evaluation_games": 0,
                "implementation": IMPLEMENTATION,
            },
        )
    print("Training complete: 3 x 3000; no independent evaluation", flush=True)


def main():
    mode = sys.argv[1]
    configure()
    plan, source = registered()
    {
        "seeds": lambda: seed_audit(plan),
        "technical": lambda: technical(plan, source),
        "gate": lambda: gate(plan, source),
        "train": lambda: study(plan, source),
    }[mode]()


if __name__ == "__main__":
    main()
