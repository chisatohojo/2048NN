"""Score frozen archived positions and generate a measured continuation budget gate."""

import gzip
import json
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.search import SCALE, action_values, choose
from learning_2048.afterstate.training import Learner, ValueNetwork, target_values
from learning_2048.afterstate.value import tiles, unpack
from learning_2048.gen2.live_archive import pair
from learning_2048.rules import move
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase620_guard import digest
from scripts.phase710_config import StopRequested, require
from scripts.phase712_replay import keyed, replay
from scripts.phase712_values import describe, gap, rankdata, tau_b
from scripts.phase713_run import RUN as PRIOR_RUN
from scripts.phase714_config import ARTIFACTS, ROOT, condition, parent, read, scale_state
from scripts.phase714_learning import TargetLearner, continue_training
from scripts.phase714_td import backup, expand, targets


def strata(phase, row):
    if phase == "713":
        empty = row["board_ranks"].count(0)
    else:
        empty = row["pre_empty"]
    return (row["group"], row["pre_tile_bucket"], min(empty // 3, 2), len(row["legal"]))


def archive_samples(plan, phase):
    p = Path(
        "artifacts/phase712/positions.jsonl.gz"
        if phase == "712"
        else "artifacts/phase713/sampled-diagnosis.jsonl.gz"
    )
    require(digest(p) == plan["diag_inputs"][p.as_posix()], "Diagnostic archive changed")
    candidates_by_stratum = defaultdict(list)
    with gzip.open(p, "rt", encoding="utf-8") as rows:
        for row in map(json.loads, rows):
            if phase == "712" and not row["group"].endswith("-5000-2"):
                continue
            key = strata(phase, row)
            step = row["step"] if phase == "713" else row["step_before_action"]
            priority = keyed(plan["sampling_seed"], phase, key, row["seed"], step)
            candidates_by_stratum[key].append((priority, row))
    counts = []
    chosen = defaultdict(list)
    for key, rows in sorted(candidates_by_stratum.items()):
        seen = set()
        for _, row in sorted(rows, key=lambda r: r[0]):
            if row["seed"] not in seen:
                chosen[key[0]].append(row)
                seen.add(row["seed"])
            if len(seen) == plan["diag_per_stratum"]:
                break
        counts.append([*key, len(rows), len(seen)])
    return chosen, counts


@lru_cache(maxsize=1)
def prior_training_index():
    rows = read(Path("artifacts/phase713/results.json"))["training"]
    return {k: v["training_index"] for k, v in rows.items()}


@lru_cache(maxsize=8)
def post_game(name, role, slot, cap):
    if role == "eval":
        game = pair(PRIOR_RUN / "evaluation" / name, slot, 0)["game"]
    else:
        index, offset = prior_training_index()[name][slot]
        game = pair(PRIOR_RUN / name / "checkpoints", index, 0)["games"][offset]["game"]
    return replay(game, cap)[0]


def vector(board, weights, depth):
    q, legal, _, _ = action_values(board, weights, depth)
    action = choose(q, legal)
    ranked = q[legal]
    immediate = candidates(board)[1][legal] / SCALE
    return {
        "q": ranked.tolist(),
        "directions": np.flatnonzero(legal).tolist(),
        "best": action,
        "gap": gap(ranked) if len(ranked) > 1 else None,
        "rank": rankdata(-ranked).tolist(),
        "immediate": immediate.tolist(),
        "continuation": (ranked - immediate).tolist(),
    }


def diagnostic(plan, budget):
    output = {"samples": {}, "phases": {}}
    frozen = {
        p["parents"][k]["name"]: parent(p["parents"][k])["learner"]
        for p in plan["pairs"]
        for k in ("1", "2")
    }
    for phase in ("712", "713"):
        groups, counts = archive_samples(plan, phase)
        output["samples"][phase] = counts
        analysis = {}
        for group, sampled in sorted(groups.items()):
            budget()
            name = "-".join(group.split("-")[:3])
            state = (
                scale_state(name, plan["scale_reference_models"][name])
                if phase == "712"
                else frozen[name]
            )
            online, target = (unpack(unbinary(state[k])) for k in ("online", "target"))
            network = ValueNetwork(unbinary(state["target"])).requires_grad_(False)
            results, post = [], []
            for row in sampled:
                if phase == "712":
                    board = np.array(row["pre_board_ranks"], np.int8)
                    following = np.array(row["post_board_ranks"], np.int8)
                else:
                    board = np.array(row["board_ranks"], np.int8)
                    role = "eval" if group.endswith("-eval") else "train"
                    raw = post_game(name, role, row["slot"], plan["step_cap"])
                    require(np.array_equal(raw[row["step"]], board), "Saved sample differs")
                    following = raw[row["step"] + 1]
                post.append(following)
                results.append(
                    {
                        "key": [
                            row["slot"],
                            row["seed"],
                            row.get("step", row.get("step_before_action")),
                        ],
                        "pre_tile_bucket": row["pre_tile_bucket"],
                        "post_max_rank": int(following.max()),
                        "pre_board": board.tolist(),
                        "post_board": following.tolist(),
                        "online": [vector(board, online, d) for d in (1, 2)],
                        "target": [vector(board, target, d) for d in (1, 2)],
                        "post_target": [vector(following, target, d) for d in (1, 2)],
                        "post_online": [vector(following, online, d) for d in (1, 2)],
                    }
                )
            post = np.asarray(post)
            first = target_values(network, post).numpy()
            second = targets(network, post)[0].numpy()
            for row, a, b in zip(results, first, second, strict=True):
                row["td1"], row["td2"] = float(a), float(b)
            by_rank = defaultdict(list)
            for row in results:
                by_rank[str(row["post_max_rank"])].append(row)
            analysis[group] = {
                "records": results,
                "by_post_max_rank": {
                    tag: diag_summary(rows) for tag, rows in sorted(by_rank.items())
                },
                "summary": diag_summary(results),
            }
        output["phases"][phase] = analysis
    write_json(ARTIFACTS / "diagnosis.json", output)


def diag_summary(rows):
    with_ranks = [tau_b(row["post_target"][0]["q"], row["post_target"][1]["q"]) for row in rows]
    return {
        "boards": len(rows),
        "td2_minus_td1": describe([r["td2"] - r["td1"] for r in rows]),
        "pre_online_disagreement": sum(
            r["online"][0]["best"] != r["online"][1]["best"] for r in rows
        ),
        "target_post_disagreement": sum(
            r["post_target"][0]["best"] != r["post_target"][1]["best"] for r in rows
        ),
        "post_rank_tau_b": describe([t for t in with_ranks if t is not None]),
        "post_terminal": sum(not r["post_target"][0]["directions"] for r in rows),
        "post_td1_online_target_choice_disagree": sum(
            r["post_target"][0]["best"] != r["post_online"][0]["best"] for r in rows
        ),
        "post_td2_online_target_choice_disagree": sum(
            r["post_target"][1]["best"] != r["post_online"][1]["best"] for r in rows
        ),
    }


def exact_reference(board, network):
    # Independent tile-value board, existing pure Python rules and hand-enumerated chance.
    def moves(b):
        for a in range(4):
            result, reward, changed = move(tuple(b), a)
            if changed:
                yield a, result, reward

    q = np.full(4, -np.inf)
    for a, after, r in moves(tiles(board)):
        empty = [i for i, v in enumerate(after) if v == 0]
        expected = 0.0
        for i in empty:
            for spawn, probability in ((2, 0.9), (4, 0.1)):
                post = list(after)
                post[i] = spawn
                choices = list(moves(post))
                best = 0.0
                if choices:
                    features = torch.tensor(
                        [
                            [
                                j * 18 + min(17, max(0, int(t).bit_length() - 1))
                                for j, t in enumerate(result)
                            ]
                            for _, result, _ in choices
                        ],
                        dtype=torch.long,
                    )
                    with torch.no_grad():
                        expect = network(features).numpy()
                    best = max(
                        reward / SCALE + v
                        for (_, _, reward), v in zip(choices, expect, strict=True)
                    )
                expected += probability / len(empty) * best
        q[a] = r / SCALE + expected
    return q


def validation(plan, parent_row):
    network = ValueNetwork(unbinary(parent_row["learner"]["target"])).requires_grad_(False)
    rng = np.random.default_rng(plan["reference_seed"])
    terminal = [1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3]
    hand = [1, 1, 0, 0] + [0] * 12
    near = terminal.copy()
    near[-2] = 0
    high = [11, 10, 9, 0, 1, 2, 1, 2, 3, 4, 3, 4, 2, 3, 2, 1]
    batch = np.array([hand, terminal, near, high, *rng.integers(0, 12, (40, 16)).tolist()], np.int8)
    measured, nodes, leaves = backup(network.arrays(), batch)
    original = np.array([exact_reference(board, network) for board in batch])
    legal = np.isfinite(original)
    require(np.array_equal(legal, np.isfinite(measured)), "Reference legal mask differs")
    require(
        np.allclose(
            measured[legal],
            original[legal],
            atol=plan["reference_atol"],
            rtol=plan["reference_rtol"],
        ),
        "Independent 2-step TD reference mismatch",
    )
    terminal_targets, _, _ = targets(network, batch)
    require(
        terminal_targets[1].item() == 0 and not terminal_targets.requires_grad,
        "Terminal/gradient state fails",
    )
    root, _, _, ends, indexes, probs = expand(batch)
    totals = np.bincount(indexes, weights=probs, minlength=len(batch) * 4).reshape(len(batch), 4)
    require(
        np.allclose(totals[legal], 1, rtol=0, atol=1e-12) and not totals[~legal].any(),
        "Spawn probability differs",
    )
    require(
        len(ends) == nodes + 1 and np.array_equal(np.isfinite(root), legal), "Branch layout differs"
    )
    terminal_branches = int(np.count_nonzero(np.diff(ends) == 0))
    ties = 0
    for q, ref in zip(measured, original, strict=True):
        if np.isfinite(ref).any() and np.argmax(q) != np.argmax(ref):
            require(
                ref.max() - ref[np.argmax(q)] <= plan["reference_atol"], "Meaningful action change"
            )
            ties += 1
    faulty = ValueNetwork(unbinary(parent_row["learner"]["target"]))
    with torch.no_grad():
        faulty.layers[-1].fill_(float("nan"))
    try:
        targets(faulty, batch)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Nonfinite TD target was accepted")
    # Constant zero leaf network allows checking root immediate reward directly.
    zeros = ValueNetwork(bytes(len(unbinary(parent_row["learner"]["online"]))))
    q, _, _ = backup(zeros.arrays(), np.array([hand], np.int8))
    expected_hand = (4 + 8 * 0.1 * 6 / 15) / SCALE
    require(np.isclose(q[0, 3], expected_hand), "Root reward or chance merge differs")
    return {
        "boards": len(batch),
        "branches": nodes,
        "leaves": leaves,
        "terminal_branches": terminal_branches,
        "max_abs_error": float(np.max(np.abs(measured[legal] - original[legal]))),
        "numerically_tied_action_changes": ties,
        "hand_left_merge_reward": float(q[0, 3]),
    }


def equivalence(plan, parent_row, template, source, budget):
    spec = condition(template, 1)
    old, new = [cls(spec, plan) for cls in (Learner, TargetLearner)]
    old.restore(parent_row["learner"])
    new.restore(parent_row["learner"])
    after, post = new.replay.data[0]
    # Copy before appending to either ring.
    after, post = after.copy(), post.copy()
    checked = 0
    for _ in range(plan["update_every"] * 3):
        a, b = old.observe(after, post), new.observe(after, post)
        if a is not None:
            require(a == {key: b[key] for key in a}, "One-step training semantics differ")
            checked += 1
    require(checked == 3 and old.snapshot() == new.snapshot(), "One-step saved state differs")

    spec = {
        **condition(template, 2),
        "id": "technical-td2",
        "game_seeds": plan["technical_game_seeds"],
    }
    full, resumed = ROOT / "technical-full", ROOT / "technical-resumed"
    continue_training(full, plan, spec, source, parent_row, budget)
    prior = parent_row["learner"]["updates"]

    def stop(_game_index, game, learner):
        if len(game.tape) >= 8 and learner.updates > prior:
            raise StopRequested("Technical boundary")

    if pair(resumed / "checkpoints", 0, 0) is None:
        try:
            continue_training(resumed, plan, spec, source, parent_row, budget, hook=stop)
        except StopRequested as exc:
            if str(exc) != "Technical boundary":
                raise
        else:
            raise AssertionError("Technical interruption did not trigger")
    staged = pair(resumed / "checkpoints", 0, 0)
    require(staged["active"] is not None, "Technical resume checkpoint must be within a game")
    continue_training(resumed, plan, spec, source, parent_row, budget)
    expected = pair(full / "checkpoints", 0, 0)
    restored = pair(resumed / "checkpoints", 1, 0)
    for field in ("learner", "batch_tiles"):
        require(expected[field] == restored[field], f"Two-step resumed state differs: {field}")
    for field in ("updates", "games"):
        whole = expected[field]
        split = staged[field] + restored[field]
        if field == "games":
            whole = [{k: v for k, v in x.items() if k != "action_ns"} for x in whole]
            split = [{k: v for k, v in x.items() if k != "action_ns"} for x in split]
        require(whole == split, f"Two-step resumed archive differs: {field}")
    return {
        "one_step_exact_updates": checked,
        "two_step_resume_games": len(spec["game_seeds"]),
        "technical_executed_games": 2 * len(spec["game_seeds"]),
    }


def benchmark(plan, parent_rows, guard):
    measurements = {}
    for depth in (1, 2):
        reports = {}
        for pool in ("uniform", "1024_enriched"):
            rng = np.random.default_rng(plan["bench_seed"])
            samples = []
            for i in range(plan["bench_repeats_per_pool"] + 2):
                guard()
                template, row = parent_rows[i % len(parent_rows)]
                learner = TargetLearner(condition(template, depth), plan)
                learner.restore(row["learner"])
                buffer = learner.replay.data[: learner.replay.size]
                if pool == "uniform":
                    batch = buffer[rng.choice(len(buffer), plan["batch"], replace=False)]
                else:
                    high = np.flatnonzero(buffer[:, 0].max(axis=1) >= 10)
                    low = np.flatnonzero(buffer[:, 0].max(axis=1) < 10)
                    count = plan["batch"] // 4
                    require(len(high) >= count, "Saved parent lacks high-tile batch material")
                    selection = np.concatenate(
                        (
                            rng.choice(high, count, replace=False),
                            rng.choice(low, plan["batch"] - count, replace=False),
                        )
                    )
                    batch = buffer[selection]
                before = learner.replay.snapshot()
                rng_state = (
                    learner.exploration.bit_generator.state,
                    learner.sampling.bit_generator.state,
                )
                started = time.perf_counter_ns()
                update = learner.gradient(batch)
                elapsed = time.perf_counter_ns() - started
                require(
                    learner.replay.snapshot() == before
                    and rng_state
                    == (
                        learner.exploration.bit_generator.state,
                        learner.sampling.bit_generator.state,
                    )
                    and all(p.grad is None for p in learner.target.parameters()),
                    "Virtual branches changed replay, RNG or target gradient",
                )
                if i >= 2:
                    samples.append(
                        {
                            "update_ms": elapsed / 1e6,
                            "target_ms": learner.target_ns / 1e6,
                            "chance_nodes": update["branches"],
                            "leaves": update["leaves"],
                            "real_high_afterstates": int(
                                np.count_nonzero(batch[:, 0].max(axis=1) >= 10)
                            ),
                        }
                    )
            reports[pool] = samples
        measurements[str(depth)] = reports
    return measurements


def project(plan, measurements, guard):
    import shutil

    config = plan["projection"]
    prev = read(Path("artifacts/phase713/results.json"))
    prior_b = [row for row in prev["training"].values() if row["depth"] == 2]
    tail = max(r["hundred_game_blocks"][-1]["mean_moves"] for r in prior_b)
    update_p75 = {
        d: max(
            float(np.percentile([row["update_ms"] for row in rows], 75)) / 1000
            for rows in pools.values()
        )
        for d, pools in measurements.items()
    }
    update_median_c = (
        float(np.median([r["update_ms"] for rows in measurements["1"].values() for r in rows]))
        / 1000
    )
    other = max(
        max(
            r["profile"]["action_seconds"] + r["profile"]["checkpoint_seconds_measured"],
            r["profile"]["seconds"] - update_median_c * r["profile"]["updates"],
        )
        / r["profile"]["steps"]
        for r in prior_b
    )
    planned_steps = {
        d: int(1500 * max(floor, tail * config["length_margin"]))
        for d, floor in config["length_floors"].items()
    }
    train = {
        d: (steps * other + (steps / plan["update_every"]) * update_p75[d]) * config["time_margin"]
        for d, steps in planned_steps.items()
    }
    evaluate = 2400 * config["eval_moves"] * config["eval_step_seconds"] * config["time_margin"]
    total = guard.elapsed + sum(train.values()) + evaluate + config["reserve_seconds"]
    previous = read(ARTIFACTS / "protection-before-resources.json")["seconds"]
    postflight = previous * config["postflight_factor"] + config["postflight_extra_seconds"]
    phase_total = time.time() - guard.phase_epoch + sum(train.values()) + evaluate + postflight
    files = list((ROOT / "technical-full" / "checkpoints").glob("*.data"))
    storage = max(p.stat().st_size for p in files) * (3000 // plan["checkpoint_games"]) * 1.5
    storage = int(storage + plan["limits"]["reserve_eval_bytes"])
    free = shutil.disk_usage(ROOT).free
    checks = {
        "training_time": guard.elapsed + sum(train.values()) < plan["limits"]["train_soft"],
        "study_time": total < plan["limits"]["evaluation_soft"],
        "whole_phase": phase_total < plan["limits"]["whole_soft"],
        "storage": storage < config["projected_artifact_ceiling"] and storage < free,
        "memory": guard.peak < plan["limits"]["rss_soft"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "training_seconds": train,
        "evaluation_seconds": evaluate,
        "study_seconds_with_reserve": total,
        "whole_phase_seconds_with_reserve": phase_total,
        "postflight_reserved_seconds": postflight,
        "projected_bytes": storage,
        "last_100_B_max_mean_moves": tail,
        "projected_moves": planned_steps,
        "nonupdate_sec_step": other,
        "update_p75_s": update_p75,
    }
