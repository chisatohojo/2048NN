"""Preregistered compatibility, seed protection and scale forecast."""

import signal
import subprocess
import sys
import time
from bisect import bisect_left
from pathlib import Path
from statistics import mean

import psutil
import torch

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import sha
from scripts.phase710_config import StopRequested, frozen, require, source_sha
from scripts.phase710_experiment import checkpoint_identity
from scripts.phase716_config import nested_seeds, read
from scripts.phase716_learning import LocalLearner
from scripts.phase716_learning import train as old_train
from scripts.phase716_technical import check_exact, samples
from scripts.phase717_config import SETTINGS, prior_generated_seeds
from scripts.phase717_learning import train
from scripts.phase717_technical import clock_check, warm
from scripts.phase718_guard import BASE, ROOT, RUN, spent

PLAN = Path("configs/phase718-plan.json")
LOCK = Path("configs/phase718-source.json")
PREVIOUS = Path("artifacts/phase717/results.json")
FIRST = Path("artifacts/phase711/results.json")
TECH = RUN / "technical"


def registered():
    plan, _ = frozen(PLAN)
    seals, source = frozen(LOCK)
    for filename, expected in seals.items():
        path = Path(filename)
        raw = subprocess.check_output(["git", "show", f"{source}:{filename}"])
        require(
            sha(raw.replace(b"\r\n", b"\n")) == expected == source_sha(path), f"Changed: {path}"
        )
    prior = read(Path("configs/phase716-plan.json"))
    require(
        plan["baseline"] == BASE
        and plan["games_per_lineage"] == 5000
        and plan["save_games"] == list(range(0, 5001, 1000))
        and plan["evaluated_milestones"] == [1000, 3000, 5000]
        and plan["evaluation_depth"] == 2
        and plan["evaluation_games"] == 200
        and len(plan["lineages"]) == 3,
        "Phase 7.18 registered design differs",
    )
    return {**plan, **{k: prior[k] for k in SETTINGS}}, source


def lineage(name, base, games):
    return {
        "id": name,
        "architecture": "local",
        "cpu_limit_ns": None,
        "initialization_seed": base + 2,
        "exploration_seed": base + 3,
        "sampling_seed": base + 4,
        "game_seeds": list(range(base + 100, base + 100 + games)),
    }


def seed_audit(plan):
    historical = set(prior_generated_seeds(read(Path("configs/phase716-plan.json"))))
    p717 = read(Path("configs/phase717-plan.json"))
    n = p717["training_seed_prefix_capacity"]
    for row in p717["pairs"]:
        base = row["seed_base"]
        historical.update(range(base + 1, base + 5))
        historical.update(range(base + 100, base + 100 + n))
    base = p717["technical_seed_base"]
    historical.update(range(base + 1, base + 5))
    historical.update(range(base + 11, base + 15))
    historical.update(range(base + 100, base + 100 + p717["technical_fixed_games"]))
    historical.update(range(base + 1010, base + 1010 + n))
    for start, count in ((p717["evaluation_seed_start"], 200), (base + 20000, 12)):
        for seed in range(start, start + count):
            historical.update((seed, seed + 2**40))
    files = [p for p in Path("configs").glob("*.json") if p != PLAN]
    files += [p for p in Path("artifacts").rglob("*seed*.json") if ROOT not in p.parents]
    for file in files:
        historical.update(nested_seeds(read(file)))
    new = [plan["bootstrap_seed"]]
    for name, base, games in [
        *((x["id"], x["seed_base"], 5000) for x in plan["lineages"]),
        ("phase718-technical-local", plan["technical_seed_base"], plan["technical_games_per_run"]),
    ]:
        spec = lineage(name, base, games)
        new.extend(spec[k] for k in ("initialization_seed", "exploration_seed", "sampling_seed"))
        new.extend(spec["game_seeds"])
    start = plan["evaluation_seed_start"]
    for seed in range(start, start + plan["evaluation_games"]):
        new.extend((seed, seed + 2**40))
    require(len(set(new)) == len(new) and not historical.intersection(new), "Seed overlap")
    ordered = sorted(new)
    ledger = Path("artifacts/phase70/legacy-seed-ledger.json")
    intervals = [
        i for r in read(ledger)["entries"] for i in r["exact_recorded_intervals_inclusive"]
    ]
    for lo, hi in intervals:
        offset = bisect_left(ordered, lo)
        require(offset == len(ordered) or ordered[offset] > hi, "Legacy seed overlap")
    return {
        "overlap": 0,
        "history_values": len(historical),
        "history_files": len(files),
        "legacy_intervals": len(intervals),
        "registered_values": len(new),
        "training_seeds": 15000,
        "evaluation_seeds": 200,
    }


def projection(plan, prior, first, legacy_bytes, tech, phase_elapsed, preflight, peak):
    p = plan["projection"]
    fits = [v for v in prior["training"].values() if v["architecture"] == "local"]
    evalu = [v for k, v in prior["evaluation"].items() if "-local-" in k]
    counts = p["late_training_complete_blocks"]
    tail = [[g for g in fit["game_blocks"] if g["games"] == 100][-counts:] for fit in fits]
    require(len(tail) == 6 and all(len(g) == counts for g in tail), "Missing training history")
    early_games = sum(f["games"] for f in fits)
    train_wall = sum(f["wall_seconds"] for f in fits)
    train_cpu = sum(f["cpu_seconds"] for f in fits)
    train_steps = sum(f["steps"] for f in fits)
    late = mean(g["mean_moves"] for blocks in tail for g in blocks)
    new_moves = 3000 * train_steps / early_games + 12000 * late
    training = 3000 * train_wall / early_games + 12000 * late * train_wall / train_steps
    local_eval = sum(e["seconds"] for e in evalu) / sum(e["games"] for e in evalu)
    local_eval *= 1800 * p["eval_moves_growth_factor"]
    first_eval = sum(r["seconds"] for key, r in first.items() if key.startswith("legacy-"))
    expected_bytes = p["new_artifact_margin"] * (
        15000 * sum(r["bytes"] for r in fits) / early_games
        + 1800 * sum(r["bytes"] for r in evalu) / sum(r["games"] for r in evalu)
        + legacy_bytes
        + 18 * 18705 * 4
        + 64 * 1024**2
    )
    pending = training + local_eval + first_eval + p["reserve_seconds"]
    total = tech + pending
    entire = (
        phase_elapsed
        + pending
        + preflight * p["postflight_factor"]
        + p["postflight_and_close_extra_seconds"]
    )
    limits = plan["limits"]
    conditions = {
        "research_forecast": total <= limits["forecast_seconds"],
        "phase_forecast": entire <= limits["phase_soft_seconds"],
        "artifact_forecast": expected_bytes <= limits["artifact_bytes"],
        "python_rss": peak <= limits["python_rss_bytes"],
    }
    return {
        "passed": all(conditions.values()),
        "conditions": conditions,
        "training_seconds": training,
        "training_cpu_seconds": training * train_cpu / train_wall,
        "training_moves": round(new_moves),
        "training_updates_approx": round(new_moves / 16),
        "local_evaluation_seconds": local_eval,
        "first_generation_seconds": first_eval,
        "forecast_seconds": total,
        "whole_phase_forecast_seconds": entire,
        "reserve_seconds": p["reserve_seconds"],
        "technical_seconds": tech,
        "forecast_artifact_bytes": round(expected_bytes),
        "technical_peak_python_rss_bytes": peak,
        "source_training_games": early_games,
        "source_training_wall_seconds": train_wall,
        "source_training_cpu_seconds": train_cpu,
        "source_training_moves": train_steps,
        "late_training_mean_moves": late,
        "old_evaluation_wall_seconds": sum(e["seconds"] for e in evalu),
        "legacy_archive_bytes": legacy_bytes,
    }


def compatibility(plan, source, guard):
    spec = lineage(
        "phase718-technical-local", plan["technical_seed_base"], plan["technical_games_per_run"]
    )
    name = spec["id"]
    warm(spec, plan)
    first, continuous, split = (TECH / n for n in ("old", "continuous", "split"))
    normal = train(continuous / name, plan, spec, source, guard)
    old_train(first / name, plan, spec, source, guard)

    def interrupt(slot, game, _clock):
        if [slot, len(game.tape)] == plan["technical_interrupt"]:
            raise StopRequested("Controlled Phase 7.18 checkpoint test")

    if pair(split / name / "clock-end", 0, 0) is None:
        try:
            train(split / name, plan, spec, source, guard, hook=interrupt)
        except StopRequested as exc:
            if str(exc) != "Controlled Phase 7.18 checkpoint test":
                raise
        else:
            raise RuntimeError("The pause test did not reach its fixed boundary")
    resumed = train(split / name, plan, spec, source, guard)
    a, b, c = [samples(path, plan, spec, source) for path in (first, continuous, split)]
    check_exact(a, b)
    check_exact(b, c)
    snapshot = pair(split / name / "checkpoints", 0, 0)
    pause = pair(split / name / "clock-end", 0, 0)
    continuation = pair(split / name / "clock-start", 1, 0)
    require(
        snapshot["identity"] == checkpoint_identity(plan, spec, source)
        and pause["cpu_ns"] == continuation["cpu_base_ns"]
        and pause["wall_ns"] == continuation["wall_base_ns"]
        and pause["cpu_ns"] >= snapshot["cpu_ns"] > 0
        and snapshot["active"] is not None,
        "Checkpoint clock or active game differs",
    )
    monitor = LocalLearner(spec, plan)
    monitor.restore(b[2])
    require(
        checksum(unbinary(b[2]["online"])) == normal["final_sha256"] == resumed["final_sha256"],
        "Final weights differ",
    )
    return {
        "games_verified": sum(len(x[0]) for x in (a, b, c)),
        "updates_each": len(b[1]),
        "clock_continuous": normal,
        "clock_resumed": resumed,
        "paused_cpu_ns": pause["cpu_ns"],
        "paused_wall_ns": pause["wall_ns"],
        "final_local_diagnostics": monitor.diagnostics(),
        "exact_state_and_replay": True,
    }


def main():
    [mode] = sys.argv[1:]
    if mode == "seeds":
        write_json(ROOT / "seed-audit.json", seed_audit(read(PLAN)))
        return
    require(mode == "research-technical", "Use registered technical allocation")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, source = registered()
    require(read(ROOT / "seed-audit.json")["overlap"] == 0, "Missing seed audit")
    require(read(ROOT / "protection-before.json")["unchanged"], "Missing old asset audit")
    require(read(ROOT.parent / "phase717" / "tests.json")["tests"] == 653, "Wrong base suite")
    before = read(ROOT / "protection-before-resources.json")["seconds"]
    start = float((RUN / f"{mode}.started").read_text())
    epoch = read(ROOT / "session.json")["start_epoch"]
    process = psutil.Process()
    prior = spent(exclude=mode)
    peak = 0
    interrupt = False

    def stop(*_):
        nonlocal interrupt
        interrupt = True

    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop)

    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        now = time.time()
        if interrupt or peak >= 950_000_000 or prior + now - start > 1650 or now - epoch > 6800:
            raise StopRequested("Technical safe stop")

    with exclusive_run(RUN / "technical.lock"):
        calibration = clock_check()
        proof = compatibility(plan, source, guard)
        profiles = read(FIRST)["profiles"][-1]["evaluation"]
        keys = [k for k in profiles if k.startswith("legacy-")]
        require(
            len(keys) == 5 and all(profiles[k]["games"] == 200 for k in keys), "Controls differ"
        )
        controls = read(Path("configs/phase710-plan.json"))["first_generation_controls"]
        for i, model in enumerate(controls):
            require(
                profiles[f"legacy-{i}"]["model_sha256"]
                == model["sha256"]
                == sha(Path(model["path"]).read_bytes()),
                "Fixed control hash differs",
            )
        legacy = Path("runs/phase711/phase711-neural-scale/evaluation")
        require(all((legacy / k).is_dir() for k in keys), "Missing legacy records")
        size = bytes_used(*(legacy / k for k in keys))
        now = time.time()
        result = projection(
            plan, read(PREVIOUS), profiles, size, prior + now - start, now - epoch, before, peak
        )
        write_json(
            ROOT / "technical-gate.json",
            {
                **result,
                "source": source,
                "clock_calibration": calibration,
                "compatibility": proof,
                "controls": {k: profiles[k] for k in keys},
            },
        )
        print(
            f"Gate {'PASS' if result['passed'] else 'HOLD'}: {result['forecast_seconds']:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
