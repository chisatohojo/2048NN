"""Measure and validate the optimized backup using the original saved data."""

import io
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.search import spawn_tree
from learning_2048.afterstate.training import Replay, ValueNetwork
from learning_2048.afterstate.value import feature_batch, first_layer, predict
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.analyze_phase713 import verified_replay
from scripts.phase613r_store import Store, sha
from scripts.phase710_config import StopRequested, require
from scripts.phase714_stages import exact_reference
from scripts.phase714_td import expand, reduce
from scripts.phase715_config import ARTIFACTS, ROOT, condition, read
from scripts.phase715_learning import OptimizedLearner, continue_training
from scripts.phase715_td import backup, fused_expand, table, unique_inputs


def examine(plan, board_sets, network):
    maximum, worst_reference = 0.0, 0.0
    boards_checked = reference_checked = leaves_checked = 0
    bit_count = 0
    for boards in board_sets:
        old = expand(np.ascontiguousarray(boards))
        fast = fused_expand(np.ascontiguousarray(boards), *table())
        require(
            all(np.array_equal(a, b) for a, b in zip(old, fast, strict=True)), "Branch tape differs"
        )
        old_q = reduce(old[0].copy(), predict(old[1], network.arrays()), *old[2:])
        fast_q = backup(network.arrays(), boards)[0]
        require(np.array_equal(np.isfinite(old_q), np.isfinite(fast_q)), "Legal Q masks differ")
        legal = np.isfinite(old_q)
        maximum = max(maximum, float(np.max(np.abs(old_q[legal] - fast_q[legal]), initial=0)))
        require(
            np.allclose(old_q, fast_q, atol=plan["reference_atol"], rtol=plan["reference_rtol"]),
            "Q tolerance exceeded",
        )
        require(np.array_equal(old_q.argmax(axis=1), fast_q.argmax(axis=1)), "Top move changed")
        bit_count += int(
            np.count_nonzero(np.all(old_q.view(np.uint64) == fast_q.view(np.uint64), axis=1))
        )
        boards_checked += len(boards)
        leaves_checked += len(old[1])
        if len(boards) <= 60:
            orthogonal = np.array([exact_reference(b, network) for b in boards])
            require(
                np.allclose(
                    fast_q, orthogonal, atol=plan["reference_atol"], rtol=plan["reference_rtol"]
                ),
                "Independent reference differs",
            )
            require(
                np.array_equal(orthogonal.argmax(axis=1), fast_q.argmax(axis=1)),
                "Independent top move differs",
            )
            worst_reference = max(
                worst_reference, float(np.max(np.abs(fast_q[legal] - orthogonal[legal]), initial=0))
            )
            reference_checked += len(boards)
    return {
        "boards": boards_checked,
        "independent_boards": reference_checked,
        "leaf_occurrences_checked": leaves_checked,
        "q_bitwise_boards": bit_count,
        "old_new_max_abs_q": maximum,
        "independent_max_abs_q": worst_reference,
        "changed_top_moves": 0,
        "branch_tapes_bitwise": True,
    }


def saved_batches(plan, parents):
    for pool in ("uniform", "1024_enriched"):
        rng = np.random.default_rng(plan["bench_seed"])
        rings = []
        for _, row in parents:
            ring = Replay(plan["capacity"])
            ring.restore(row["learner"]["replay"])
            rings.append(ring)
        for i in range(plan["bench_repeats_per_pool"] + 2):
            index = i % len(parents)
            buffer = rings[index].data
            if pool == "uniform":
                selection = rng.choice(len(buffer), plan["batch"], replace=False)
            else:
                high = np.flatnonzero(buffer[:, 0].max(axis=1) >= 10)
                low = np.flatnonzero(buffer[:, 0].max(axis=1) < 10)
                n = plan["batch"] // 4
                selection = np.concatenate(
                    (
                        rng.choice(high, n, replace=False),
                        rng.choice(low, plan["batch"] - n, replace=False),
                    )
                )
            yield pool, i, index, buffer[selection]


def auxiliary_boards(plan):
    old = read(Path("artifacts/phase714/diagnosis.json"))
    rows = [
        r for block in old["phases"].values() for group in block.values() for r in group["records"]
    ]
    rng = np.random.default_rng(plan["extra_reference_seed"])
    filters = {
        "low": lambda b: max(b) <= 7,
        "near_terminal": lambda b: 0 < b.count(0) <= 2,
    }
    out = {}
    for label, allowed in filters.items():
        candidates_ = [r["post_board"] for r in rows if allowed(r["post_board"])]
        ids = rng.choice(len(candidates_), plan["batch"], replace=False)
        out[label] = np.array([candidates_[i] for i in ids], np.int8)
    return out


@njit(cache=True)
def chance_probe(boards):
    all_boards = np.empty((len(boards) * 128, 16), np.int8)
    count = 0
    for board in boards:
        after, _, mask = candidates(board)
        spawned, _, _ = spawn_tree(after, mask)
        all_boards[count : count + len(spawned)] = spawned
        count += len(spawned)
    return all_boards[:count]


@njit(cache=True)
def move_probe(boards):
    tally = 0
    for board in boards:
        _, gains, legal = candidates(board)
        tally += len(gains) + np.count_nonzero(legal)
    return tally


def profile(boards, parameters):
    def measured(callback, *args):
        t = time.perf_counter_ns()
        result = callback(*args)
        return result, (time.perf_counter_ns() - t) / 1e6

    boards, copy_ms = measured(np.ascontiguousarray, boards)
    old, expand_ms = measured(expand, boards)
    root, leaves, rewards, ends, parents, probs = old
    unique, dedup_ms = measured(unique_inputs, leaves)
    u, inverse = unique
    _, encode_probe_ms = measured(feature_batch, leaves)
    _, leafcopy_ms = measured(leaves.copy)
    w1, b1, w2, b2, w3, b3 = parameters
    hidden, first_ms = measured(first_layer, leaves, w1, b1)

    def tail():
        return (np.tanh(np.tanh(hidden) @ w2 + b2) @ w3 + b3).reshape(-1)

    value, tail_ms = measured(tail)
    _, reduce_ms = measured(reduce, root, value, rewards, ends, parents, probs)
    spawn, chance_probe_ms = measured(chance_probe, boards)
    _, move_probe_ms = measured(move_probe, spawn)
    _, fused_ms = measured(fused_expand, boards, *table())
    old_costs = {}
    for label, fused in (("dedup_only", False), ("optimized", True)):
        _, old_costs[label] = measured(
            lambda selected=fused: backup(parameters, boards, fused=selected)
        )
    return {
        "boards": len(boards),
        "requests": len(leaves),
        "unique": len(u),
        "chance_nodes": len(parents),
        "inverse_bytes": inverse.nbytes,
        "contiguous_copy_ms": copy_ms,
        "leaf_copy_probe_ms": leafcopy_ms,
        "materialized_encode_probe_ms": encode_probe_ms,
        "old_expand_fused_ms": expand_ms,
        "old_root_chance_probe_ms": chance_probe_ms,
        "old_child_legal_afterstate_probe_ms": move_probe_ms,
        "old_encode_first_layer_ms": first_ms,
        "old_remaining_inference_ms": tail_ms,
        "old_aggregation_ms": reduce_ms,
        "optimized_expand_ms": fused_ms,
        "dedup_lookup_ms": dedup_ms,
        **{k + "_target_ms": v for k, v in old_costs.items()},
    }


def max_array_difference(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)), initial=0))


def snapshot_difference(old, new):
    exact = {k: old[k] == new[k] for k in old}
    floats = {
        k: max_array_difference(
            np.frombuffer(unbinary(old[k]), "<f4"), np.frombuffer(unbinary(new[k]), "<f4")
        )
        for k in ("online", "target")
    }
    optimizer = []
    for row in (old, new):
        optimizer.append(
            torch.load(
                io.BytesIO(unbinary(row["optimizer"])), map_location="cpu", weights_only=True
            )
        )
    left, right = optimizer
    shape_equal = (
        left["param_groups"] == right["param_groups"]
        and left["state"].keys() == right["state"].keys()
        and all(ls.keys() == right["state"][k].keys() for k, ls in left["state"].items())
    )
    require(shape_equal, "Optimizer layout differs")
    floats["optimizer"] = max(
        (
            max_array_difference(ls[name].numpy(), right["state"][k][name].numpy())
            for k, ls in left["state"].items()
            for name in ls
        ),
        default=0.0,
    )
    return {"bitwise_fields": exact, "max_absolute": floats}


def local_update(plan, template, row, batch, force_sync=False):
    learners = [
        OptimizedLearner({**condition(template, depth), "reference_backend": reference}, plan)
        for depth, reference in ((1, True), (2, True), (2, False))
    ]
    for learner in learners:
        learner.restore(row["learner"])
        if force_sync:
            learner.updates = plan["sync_every"] - 1
        learner.trace_targets = True
    prior = learners[0].syncs
    order = (2, 1, 0) if batch[0, 0, 0] % 2 else (0, 1, 2)
    metrics = [None, None, None]
    samples = [None, None, None]
    for i in order:
        learner = learners[i]
        begin = time.perf_counter_ns()
        samples[i] = learner.gradient(batch)
        elapsed = time.perf_counter_ns() - begin
        metrics[i] = {"update_ms": elapsed / 1e6, "target_ms": learner.target_ns / 1e6}
    old, new = learners[1:]
    left, right = samples[1:]
    c, d = old.snapshot(), new.snapshot()
    summary = snapshot_difference(c, d)
    summary.update(
        {
            "td_bitwise": np.array_equal(
                np.asarray(left["target_vector"], np.float32).view(np.uint32),
                np.asarray(right["target_vector"], np.float32).view(np.uint32),
            ),
            "td_max_abs": max_array_difference(
                np.asarray(left["target_vector"]), np.asarray(right["target_vector"])
            ),
            "loss_absolute_delta": abs(left["loss"] - right["loss"]),
            "gradient_max_abs": max(
                max_array_difference(a.grad.numpy(), b.grad.numpy())
                for a, b in zip(old.online.parameters(), new.online.parameters(), strict=True)
            ),
            "gradient_bitwise": all(
                np.array_equal(a.grad.numpy().view(np.uint32), b.grad.numpy().view(np.uint32))
                for a, b in zip(old.online.parameters(), new.online.parameters(), strict=True)
            ),
            "loss_bitwise": left["loss"] == right["loss"],
            "sync_forced_and_seen": force_sync and old.syncs == new.syncs == prior + 1,
        }
    )
    require(
        all(summary["bitwise_fields"][k] for k in c if k not in ("online", "target", "optimizer")),
        "Replay or RNG changed",
    )
    require(
        max(
            *summary["max_absolute"].values(),
            summary["td_max_abs"],
            summary["loss_absolute_delta"],
            summary["gradient_max_abs"],
        )
        <= plan["reference_atol"],
        "Update tolerance exceeded",
    )
    if force_sync:
        require(summary["sync_forced_and_seen"], "Synchronization did not run")
    return metrics, summary


def trajectory(plan, template, row, source, budget):
    settings = {
        **condition(template, 2),
        "id": "phase715-tech",
        "game_seeds": plan["technical_game_seeds"],
        "trace_targets": True,
    }
    roots = [ROOT / f"technical-{x}" for x in ("old", "full", "resumed")]
    for folder, reference in zip(roots[:2], (True, False), strict=True):
        continue_training(
            folder, plan, {**settings, "reference_backend": reference}, source, row, budget
        )
    original = row["learner"]["updates"]

    def stop(_slot, game, learner):
        if len(game.tape) >= 8 and learner.updates > original:
            raise StopRequested("Technical stop")

    if pair(roots[2] / "checkpoints", 0, 0) is None:
        try:
            continue_training(roots[2], plan, settings, source, row, budget, hook=stop)
        except StopRequested as error:
            if str(error) != "Technical stop":
                raise
        else:
            raise AssertionError("Missed technical interruption")
    require(
        pair(roots[2] / "checkpoints", 0, 0)["active"] is not None, "Checkpoint was not midgame"
    )
    continue_training(roots[2], plan, settings, source, row, budget)

    def read_training(folder):
        games, updates, latest = [], [], None
        for _, rec in Store(folder / "checkpoints").iter_records():
            latest = rec
            for entry in rec["games"]:
                game = entry["game"]
                verified_replay(
                    game, plan, settings["id"], len(games), settings["game_seeds"][len(games)]
                )
                games.append({k: v for k, v in entry.items() if k != "action_ns"})
            updates.extend(rec["updates"])
        return games, updates, latest

    old, fast, resumed = map(read_training, roots)
    require(
        fast[0:2] == resumed[0:2]
        and fast[2]["learner"] == resumed[2]["learner"]
        and fast[2]["batch_tiles"] == resumed[2]["batch_tiles"],
        "Optimized restart differs",
    )
    same_paths = old[0] == fast[0]
    require(same_paths, "Old/new real trajectories differ")
    difference = snapshot_difference(old[2]["learner"], fast[2]["learner"])
    metric_gap = max(
        (
            max_array_difference(np.asarray(a["target_vector"]), np.asarray(b["target_vector"]))
            for a, b in zip(old[1], fast[1], strict=True)
        ),
        default=0,
    )
    require(
        max(*difference["max_absolute"].values(), metric_gap) <= plan["reference_atol"],
        "Trajectory value drift too large",
    )
    require(
        all(
            difference["bitwise_fields"][k]
            for k in old[2]["learner"]
            if k not in ("online", "target", "optimizer")
        ),
        "Final operational state differs",
    )
    return {
        "games_total": len(old[0]) + len(fast[0]) + len(resumed[0]),
        "same_real_trajectories": same_paths,
        "updates": len(old[1]),
        "update_records_bitwise": old[1] == fast[1],
        "td_vector_max_abs": metric_gap,
        "restored_bitwise": True,
        "last_state": difference,
    }


def diagnostics(plan, parents, budget):
    batches = list(saved_batches(plan, parents))
    historical = read(Path("artifacts/phase714/technical-gate.json"))["measurements"]["2"]
    for pool, i, _idx, b in batches:
        if i >= 2:
            observed = int(np.count_nonzero(b[:, 0].max(axis=1) >= 10))
            require(
                observed == historical[pool][i - 2]["real_high_afterstates"],
                "Historical sample generation differs",
            )
    aux = auxiliary_boards(plan)
    net = ValueNetwork(unbinary(parents[0][1]["learner"]["target"])).requires_grad_(False)
    rng = np.random.default_rng(plan["reference_seed"])
    terminal = [1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3]
    near = terminal.copy()
    near[-2] = 0
    hand = [1, 1] + [0] * 14
    high = [11, 10, 9, 0, 1, 2, 1, 2, 3, 4, 3, 4, 2, 3, 2, 1]
    base = np.array([hand, terminal, near, high, *rng.integers(0, 12, (40, 16)).tolist()], np.int8)
    extra = rng.choice(np.concatenate(list(aux.values())), 8, replace=False)
    reference = examine(
        plan, [np.concatenate((base, extra)), *[b[:, 1] for _, _, _, b in batches]], net
    )
    proof = {}
    for pool, boards in aux.items():
        profile(boards, net.arrays())
        proof[pool] = [profile(boards, net.arrays()) for _ in range(5)]
    readings = {d: {} for d in ("1", "old2", "2")}
    equality = []
    fingerprints = []
    for pool, i, idx, b in batches:
        budget()
        profile_row = profile(b[:, 1], net.arrays())
        template, row = parents[idx]
        stats, match = local_update(plan, template, row, b)
        if i >= 2:
            for ident, measurement in zip(readings, stats, strict=True):
                readings[ident].setdefault(pool, []).append(measurement)
            proof.setdefault(pool, []).append(profile_row)
            equality.append(match)
            fingerprints.append(sha(b.tobytes()))
    _, sync = local_update(plan, *parents[0], batches[0][3], force_sync=True)
    return readings, {
        "profiling": proof,
        "batches_sha256": fingerprints,
        "batch_update_equivalence": equality,
        "forced_target_sync": sync,
        "numeric": reference,
    }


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
