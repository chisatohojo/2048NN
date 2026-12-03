"""Pre-registered compatibility, replay and resource gate."""

import io
import time

import numpy as np
import torch

from learning_2048.afterstate import local_value, value
from learning_2048.afterstate.game import Game, decode_timing, evaluate_game, spawn_entry, unbinary
from learning_2048.afterstate.training import Learner, input_features, target_values
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.analyze_phase713 import verified_replay
from scripts.phase78_guard import bytes_used
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, seal
from scripts.phase710_experiment import train as frozen_train
from scripts.phase716_config import ROOT, RUN, TECH, evaluation_seeds, paired_specs, read
from scripts.phase716_learning import LocalLearner, final_parameters, policy, train


def samples(root, plan, spec, source):
    name = spec["id"]
    rows = list(checkpoint_rows(root / name, checkpoint_identity(plan, spec, source)))
    games, updates = [], []
    state = None
    for _, checkpoint in rows:
        state = checkpoint["learner"]
        for row in checkpoint["games"]:
            game = row["game"]
            slot = len(games)
            verified_replay(game, plan, name, slot, spec["game_seeds"][slot])
            games.append(game)
        updates.extend(
            {k: v for k, v in u.items() if k != "elapsed_ns"} for u in checkpoint["updates"]
        )
    require(len(games) == len(spec["game_seeds"]), "Incomplete technical archive")
    return games, updates, state


def compare_state(left, right):
    require(left.keys() == right.keys(), "Learner state fields differ")
    for key in left.keys() - {"optimizer"}:
        require(left[key] == right[key], f"Reproduced training differs: {key}")
    a, b = [
        torch.load(io.BytesIO(unbinary(row["optimizer"])), map_location="cpu", weights_only=True)
        for row in (left, right)
    ]
    require(
        a["param_groups"] == b["param_groups"] and a["state"].keys() == b["state"].keys(),
        "Adam metadata differs",
    )
    for address, fields in a["state"].items():
        require(fields.keys() == b["state"][address].keys(), "Adam fields differ")
        for key, tensor in fields.items():
            require(torch.equal(tensor, b["state"][address][key]), "Adam values differ")


def check_exact(left, right):
    require(left[:2] == right[:2], "Game, score, RNG or TD updates differ")
    compare_state(left[2], right[2])


def ms_per_call(call, repeats=32):
    call()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return [float(np.median(elapsed)), float(np.percentile(elapsed, 95))]


def measure(plan, source, spec, profile, games, evaluation):
    name, structure = spec["id"], spec["architecture"]
    predict = local_value.predict if structure == "local" else value.predict
    params, _ = final_parameters(TECH / "full", plan, spec, source)
    boards = np.array([value.ranks(g[k]["board"]) for g in games for k in ("start", "finish")])
    boards = np.resize(boards, (128, 16))
    choices = [candidates(board) for board in boards[:16]]
    rng = np.random.default_rng(spec["initialization_seed"])
    before = rng.bit_generator.state
    depth_costs = {}
    for depth in (1, 2):
        decide = policy(structure, params, depth)
        depth_costs[str(depth)] = ms_per_call(
            lambda decide=decide: [
                decide(board, choice, rng)
                for board, choice in zip(boards[:16], choices, strict=True)
            ]
        )
        depth_costs[str(depth)] = [cost / len(choices) for cost in depth_costs[str(depth)]]
    require(before == rng.bit_generator.state, "Inference consumed RNG")
    root = TECH / "full" / name
    durations = [
        row["elapsed_ns"]
        for _, ckpt in checkpoint_rows(root, checkpoint_identity(plan, spec, source))
        for row in ckpt["updates"]
    ]
    require(durations, "No technical updates observed")
    return {
        **profile,
        "median_p95_single_value_ms": ms_per_call(lambda: predict(boards[:1], params)),
        "median_p95_128_value_ms": ms_per_call(lambda: predict(boards, params)),
        "median_p95_decision_ms": depth_costs,
        "td_update_ms": (np.percentile(durations, [50, 75, 95]) / 1e6).tolist(),
        "late_mean_train_moves": float(
            np.mean([g["step_count"] for g in games[len(games) // 2 :]])
        ),
        "mean_train_moves": profile["steps"] / profile["games"],
        "mean_train_seconds": profile["seconds"] / profile["games"],
        "checkpoint_max_bytes": max(
            p.stat().st_size for p in (root / "checkpoints").glob("*.data")
        ),
        "checkpoint_tree_bytes": bytes_used(root / "checkpoints"),
        "evaluation": evaluation,
    }


def technical(plan, source, budget):
    specs = list(paired_specs(0, plan["technical_seed_base"], plan["technical_training_games"]))
    selected = evaluation_seeds(plan, technical=True)
    measured = {}
    fingerprints = []
    for spec in specs:
        architecture, name = spec["architecture"], spec["id"]
        learner = {"mlp": Learner, "local": LocalLearner}[architecture](spec, plan)
        decoder = {"mlp": value.unpack, "local": local_value.unpack}[architecture]
        board = np.array([0, 1, 1, 0, 0, 2, 3, 0, 2, 3, 1, 0, 0, 1, 0, 0], dtype=np.int8)
        choices = candidates(board)
        spawn_entry(choices[0][0], 0, 0.5, 0.5)
        for depth in (1, 2):
            policy(architecture, decoder(learner.initial), depth)(board, choices, None)
        policy(architecture, learner.parameters, 1)(board, choices, None)
        target_values(learner.target, np.tile(board, (plan["batch"], 1)))
        learner.online(input_features(board[None])).sum().backward()
        del learner

        profile = train(TECH / "full" / name, plan, spec, source, budget)
        normal = samples(TECH / "full", plan, spec, source)
        if architecture == "mlp":
            short = {**spec, "game_seeds": spec["game_seeds"][:8]}
            frozen_train(TECH / "old" / name, plan, short, source, budget, progress=False)
            train(TECH / "compat" / name, plan, short, source, budget)
            old, actual = [
                samples(TECH / stage, plan, short, source) for stage in ("old", "compat")
            ]
            check_exact(old, actual)
            fingerprints.append({"structure": architecture, "games": [24, 8, 8], "exact": True})
        else:

            def stop(slot, game, learner):
                if slot == 12 and len(game.tape) == 7 and learner.updates > 0:
                    raise StopRequested("Intentional active-game restart")

            marker = TECH / "restart" / name / "checkpoints"
            identity = checkpoint_identity(plan, spec, source)
            prior_stop = any(row["active"] for _, row in checkpoint_rows(marker.parent, identity))
            if not prior_stop:
                try:
                    train(TECH / "restart" / name, plan, spec, source, budget, hook=stop)
                except StopRequested as exc:
                    if str(exc) != "Intentional active-game restart":
                        raise
                else:
                    raise RuntimeError("Restart hook not reached")
            train(TECH / "restart" / name, plan, spec, source, budget)
            check_exact(normal, samples(TECH / "restart", plan, spec, source))
            fingerprints.append({"structure": architecture, "games": [24, 24], "exact": True})

        params, weight_sha = final_parameters(TECH / "full", plan, spec, source)
        evaluation = {}
        for depth in (1, 2):
            key = f"{name}-neural{depth}"
            decide = policy(architecture, params, depth)
            rows, step_cost = [], []
            # Store separate per-game execution timings in the gate, independent of inference P95.
            for slot, seed in enumerate(selected):
                budget()
                folder = TECH / "evaluation" / key
                result = pair(folder, slot, 0)
                if result is None:
                    clock = time.perf_counter()
                    result = evaluate_game(Game(seed, plan["step_cap"]), key, slot, decide, budget)
                    elapsed = time.perf_counter() - clock
                    result.update(id=f"{key}-{slot}", model_sha256=weight_sha, seconds=elapsed)
                    seal(folder, slot, result)
                elapsed = result["seconds"]
                require(result["model_sha256"] == weight_sha, "Technical weights differ")
                game = result["game"]
                verified_replay(game, plan, key, slot, seed)
                rows.append(game["step_count"])
                step_cost.append(elapsed / game["step_count"])
            timings = np.concatenate(
                [decode_timing(pair(TECH / "evaluation" / key, i, 0)) for i in range(len(selected))]
            )
            evaluation[str(depth)] = {
                "games": len(rows),
                "average_moves": float(np.mean(rows)),
                "p75_seconds_per_step": float(np.percentile(step_cost, 75)),
                "average_inference_ms": float(timings.mean() / 1e6),
                "p95_inference_ms": float(np.percentile(timings, 95) / 1e6),
                "max_saved_bytes": max(
                    p.stat().st_size for p in (TECH / "evaluation" / key).glob("*.data")
                ),
            }
        measured[architecture] = measure(plan, source, spec, profile, normal[0], evaluation)
    proof = {"models": measured, "compatibility": fingerprints, "technical_games": 120}
    return {**proof, **project(plan, measured, budget)}


def project(plan, measured, budget):
    p = plan["projection"]
    training, evaluation = {}, {}
    estimated_bytes = bytes_used(ROOT, RUN)
    for architecture, row in measured.items():
        moves = max(
            p["training_moves_floor"], p["length_multiplier"] * row["late_mean_train_moves"]
        )
        non_update = max(0, row["seconds"] - row["update_seconds"]) / row["steps"]
        per_game = p["fixed_training_s_per_game"] + moves * (
            non_update + row["td_update_ms"][1] / 1000 / plan["update_every"]
        )
        training[architecture] = p["cost_multiplier"] * per_game * plan["training_games"] * 3
        estimated_bytes += 120 * (plan["capacity"] * 32 + row["checkpoint_max_bytes"])
        for depth, stats in row["evaluation"].items():
            moves = max(
                p["evaluation_moves_floor"], p["length_multiplier"] * stats["average_moves"]
            )
            per_game = p["fixed_evaluation_s_per_game"] + moves * stats["p75_seconds_per_step"]
            evaluation[f"{architecture}-{depth}"] = (
                p["cost_multiplier"] * per_game * plan["evaluation_games"] * 3
            )
            estimated_bytes += 2 * stats["max_saved_bytes"] * plan["evaluation_games"] * 3
    research = (
        budget.research_seconds
        + sum(training.values())
        + sum(evaluation.values())
        + p["reserve_seconds"]
    )
    preflight = read(ROOT / "protection-before-resources.json")["seconds"]
    phase = (
        budget.phase_seconds
        + research
        - budget.research_seconds
        + preflight * p["postflight_factor"]
        + p["postflight_extra_seconds"]
    )
    return {
        "training_seconds": training,
        "evaluation_seconds": evaluation,
        "forecast_research_seconds": research,
        "forecast_phase_seconds": phase,
        "estimated_artifact_bytes": estimated_bytes,
        "technical_seconds": budget.research_seconds,
        "peak_python_rss_bytes": budget.peak,
        "passed": research <= plan["limits"]["research_soft_seconds"]
        and phase <= plan["limits"]["phase_soft_seconds"]
        and estimated_bytes <= p["projected_artifact_ceiling"],
    }
