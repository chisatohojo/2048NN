"""Phase 7.17 compatibility, process clock calibration and cost projection."""

import time

import numpy as np
import psutil
import torch

from learning_2048.afterstate import local_value, value
from learning_2048.afterstate.game import Game, decode_timing, evaluate_game, spawn_entry
from learning_2048.afterstate.training import input_features, target_values
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.analyze_phase713 import verified_replay
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import encode
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, seal
from scripts.phase716_learning import policy
from scripts.phase716_learning import train as legacy_train
from scripts.phase716_technical import check_exact, samples
from scripts.phase717_config import ARCHITECTURES, STUDY, TECH, evaluation_seeds, lineage, read
from scripts.phase717_guard import ROOT, RUN
from scripts.phase717_learning import LEARNERS, SECOND, Clock, journal, train, weights


def clock_check():
    process = psutil.Process()
    sleep_clock = Clock()
    time.sleep(0.12)
    idle = sleep_clock.read()
    before = process.cpu_times()
    load_clock = Clock()
    counter = 0
    end = time.perf_counter() + 0.18
    while time.perf_counter() < end:
        counter += sum(range(1000))
    busy = load_clock.read()
    after = process.cpu_times()
    measured = (after.user - before.user + after.system - before.system) * SECOND
    require(
        idle["wall_ns"] >= 100_000_000
        and idle["cpu_ns"] < 70_000_000
        and counter > 0
        and busy["cpu_ns"] >= 60_000_000
        and abs(measured - busy["cpu_ns"]) <= 50_000_000,
        "Process CPU clock calibration differs from OS user+kernel ticks",
    )
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1
        and 1 <= len(process.cpu_affinity()) <= 2
        and not process.children(recursive=True),
        "Worker or CPU setting differs",
    )
    return {
        "idle": idle,
        "busy": busy,
        "os_cpu_ns": round(measured),
        "clock_resolution_ns": time.get_clock_info("process_time").resolution * SECOND,
        "affinity": process.cpu_affinity(),
        "torch_threads": torch.get_num_threads(),
    }


def decoder(architecture):
    return local_value.unpack if architecture == "local" else value.unpack


def warm(spec, plan):
    architecture = spec["architecture"]
    learner = LEARNERS[architecture](spec, plan)
    board = np.array([0, 1, 1, 0, 0, 2, 3, 0, 2, 3, 1, 0, 0, 1, 0, 0], dtype=np.int8)
    choices = candidates(board)
    spawn_entry(choices[0][0], 0, 0.5, 0.5)
    policy(architecture, learner.parameters, 1)(board, choices, None)
    policy(architecture, decoder(architecture)(learner.initial), 2)(board, choices, None)
    target_values(learner.target, np.tile(board, (plan["batch"], 1)))
    learner.online(input_features(board[None])).sum().backward()


def verify_timed(folder, plan, spec, source, result):
    identity = checkpoint_identity(plan, spec, source)
    count = index = payload = previous_cpu = 0
    for ref, checkpoint in checkpoint_rows(folder, identity):
        for row in checkpoint["games"]:
            verified_replay(row["game"], plan, spec["id"], count, spec["game_seeds"][count])
            require(previous_cpu <= row["cpu_ns"] <= result["cpu_ns"], "Game CPU clock differs")
            previous_cpu = row["cpu_ns"]
            count += 1
            payload += len(encode(row))
        index = ref["index"] + 1
    require(
        count == result["games"]
        and index > 0
        and checkpoint["active"] is None
        and result["previous_game_boundary_cpu_ns"] < spec["cpu_limit_ns"] <= result["cpu_ns"]
        and result["cpu_ns"] - spec["cpu_limit_ns"] <= 3 * SECOND,
        "Boundary timing or completion differs",
    )
    return payload / count


def fixed_test(plan, source, spec, budget):
    name = spec["id"]
    old, clean, resumed = [TECH / role for role in ("legacy", "fixed", "resumed")]
    legacy_train(old / name, plan, spec, source, budget)
    train(clean / name, plan, spec, source, budget)
    resume_folder = resumed / name
    identity = checkpoint_identity(plan, spec, source)

    def interrupt(slot, game, _clock):
        if slot == 12 and len(game.tape) == 7:
            raise StopRequested("Controlled interrupted game")

    number, first = journal(resume_folder, identity)
    if number == 0:
        try:
            train(resume_folder, plan, spec, source, budget, hook=interrupt)
        except StopRequested as exc:
            if str(exc) != "Controlled interrupted game":
                raise
        else:
            raise RuntimeError("Checkpoint interrupt was not reached")
        number, first = journal(resume_folder, identity)
    require(number in (1, 2), "Unexpected technical CPU journal")
    first = pair(resume_folder / "clock-end", 0, 0)
    selected = pair(resume_folder / "checkpoints", 0, 0)
    require(
        first["status"] == "paused"
        and first["games"] == selected["complete_games"] == 12
        and first["cpu_ns"] >= selected["cpu_ns"] > 0
        and selected["active"] is not None,
        "Active checkpoint did not preserve CPU time",
    )
    last = train(resume_folder, plan, spec, source, budget)
    extend = pair(resume_folder / "clock-start", 1, 0)
    require(
        extend["cpu_base_ns"] == first["cpu_ns"]
        and extend["wall_base_ns"] == first["wall_ns"]
        and last["cpu_ns"] > extend["cpu_base_ns"],
        "CPU or wall usage reset on resume",
    )
    reference, normal, split = [samples(p, plan, spec, source) for p in (old, clean, resumed)]
    check_exact(reference, normal)
    check_exact(normal, split)
    return {
        "games_per_mode": len(normal[0]),
        "updates_per_mode": len(normal[1]),
        "equal": True,
        "paused_cpu_ns": first["cpu_ns"],
        "resumed_cpu_ns": last["cpu_ns"],
        "paused_wall_ns": first["wall_ns"],
        "resumed_wall_ns": last["wall_ns"],
    }


def timed_evaluation(plan, architecture, raw, sha_, budget):
    key = f"phase717-tech-eval-{architecture}"
    folder = TECH / "evaluation" / key
    decide = policy(architecture, decoder(architecture)(raw), 2)
    steps, costs, timing = [], [], []
    seeds = evaluation_seeds(plan, technical=True)
    for slot, seed in enumerate(seeds):
        budget()
        row = pair(folder, slot, 0)
        if row is None:
            clock = time.perf_counter()
            row = evaluate_game(Game(seed, plan["step_cap"]), key, slot, decide, budget)
            row.update(id=f"{key}-{slot}", sha256=sha_, seconds=time.perf_counter() - clock)
            seal(folder, slot, row)
        require(row["sha256"] == sha_, "Technical model changed")
        game = row["game"]
        verified_replay(game, plan, key, slot, seed)
        steps.append(game["step_count"])
        costs.append(row["seconds"] / steps[-1])
        timing.append(decode_timing(row))
    ns = np.concatenate(timing)
    return {
        "games": len(steps),
        "mean_steps": float(np.mean(steps)),
        "game_wall_p75_s_per_move": float(np.percentile(costs, 75)),
        "inference_mean_ms": float(np.mean(ns) / 1e6),
        "inference_p95_ms": float(np.percentile(ns, 95) / 1e6),
        "max_game_bytes": max(p.stat().st_size for p in folder.glob("*.data")),
    }


def project(plan, data, budget):
    p = plan["projection"]
    prior = read(ROOT.parent / "phase716" / "results.json")
    ratios = [r["timed"]["wall_ns"] / r["timed"]["cpu_ns"] for r in data.values()]
    ratio = max(p["training_wall_ratio_floor"], p["training_ratio_margin"] * max(ratios))
    model_limit = plan["cpu_seconds"] * (1 + plan["overrun_fraction"])
    training_seconds = 12 * (model_limit * ratio + p["training_excluded_wall_seconds_per_model"])
    evaluation = {}
    needed = bytes_used(ROOT, RUN)
    for architecture, row in data.items():
        old_train = [r for r in prior["training"].values() if r["architecture"] == architecture]
        old_eval = [
            r
            for name, r in prior["evaluation"].items()
            if f"-{architecture}-" in name and name.endswith("neural2")
        ]
        m = row["evaluation"]
        length = max(
            p["evaluation_moves_floor"],
            m["mean_steps"] * p["technical_moves_multiplier"],
            max(r["mean_moves"] for r in old_eval) * p["prior_moves_multiplier"],
        )
        move_cost = max(
            m["game_wall_p75_s_per_move"], max(r["seconds"] / r["steps"] for r in old_eval)
        )
        games = plan["evaluation_games"] * 6
        evaluation[architecture] = games * length * move_cost * p["evaluation_time_multiplier"]
        archive = max(r["bytes"] * max(1, model_limit * ratio / r["seconds"]) for r in old_train)
        timed = row["timed"]
        outcomes = timed["games"] * SECOND / timed["cpu_ns"] * model_limit * row["game_bytes"]
        needed += 6 * (archive + outcomes)
        needed += (
            games * max(m["max_game_bytes"], max(r["bytes"] / r["games"] for r in old_eval)) * 2
        )
    artifact_bytes = round(needed * p["artifact_safety_multiplier"])
    remaining = training_seconds + sum(evaluation.values()) + p["reserve_seconds"]
    research = budget.research_seconds + remaining
    pre = read(ROOT / "protection-before-resources.json")["seconds"]
    phase = (
        budget.phase_seconds
        + remaining
        + pre * p["postflight_factor"]
        + p["postflight_extra_seconds"]
    )
    return {
        "passed": research <= plan["limits"]["study_soft_seconds"]
        and phase <= plan["limits"]["phase_soft_seconds"]
        and artifact_bytes <= p["artifact_peak_ceiling"],
        "training_seconds": training_seconds,
        "training_wall_cpu_ratio": ratio,
        "evaluation_seconds": evaluation,
        "forecast_research_seconds": research,
        "forecast_phase_seconds": phase,
        "forecast_artifact_bytes": artifact_bytes,
        "technical_seconds": budget.research_seconds,
        "technical_python_peak_rss": budget.peak,
    }


def technical(plan, source, budget):
    require(not STUDY.exists(), "Formal work started before technical proof")
    calibration = clock_check()
    data = {}
    for architecture in ARCHITECTURES:
        base = plan["technical_seed_base"]
        fixed = lineage(architecture, 0, base, plan["technical_fixed_games"], None)
        warm(fixed, plan)
        proof = fixed_test(plan, source, fixed, budget)
        timed = lineage(
            architecture,
            0,
            base + 10,
            plan["training_seed_prefix_capacity"],
            plan["technical_cpu_seconds"],
            offset=1000,
        )
        result = train(TECH / "timed" / timed["id"], plan, timed, source, budget)
        size = verify_timed(TECH / "timed" / timed["id"], plan, timed, source, result)
        raw, record = weights(TECH / "timed", plan, timed, source)
        evaluation = timed_evaluation(plan, architecture, raw, record["sha256"], budget)
        data[architecture] = {
            "fixed": proof,
            "timed": result,
            "evaluation": evaluation,
            "game_bytes": size,
            "budget_overrun_ns": result["cpu_ns"] - timed["cpu_limit_ns"],
        }
    count = sum(
        3 * r["fixed"]["games_per_mode"] + r["timed"]["games"] + r["evaluation"]["games"]
        for r in data.values()
    )
    return {
        "calibration": calibration,
        "models": data,
        "technical_games_verified": count,
        **project(plan, data, budget),
    }
