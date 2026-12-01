"""Replay sealed Phase 7.13 records and report paired experience and performance."""

import gzip
import json
from collections import Counter

import numpy as np
from numba import njit

from learning_2048.afterstate.game import decode_timing, unbinary
from learning_2048.afterstate.training import Replay
from learning_2048.afterstate.value import checksum, unpack
from learning_2048.gen2.live_archive import layout, pair
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from scripts.analyze_phase710 import small_summary, update_summary
from scripts.phase70_support import write_json
from scripts.phase75_analyze import paired_delta
from scripts.phase710_config import require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase712_replay import Cohort, Coverage, Sample, replay
from scripts.phase712_values import action_summary, by, direction_record, value_summary
from scripts.phase713_learning import final_parameters
from scripts.phase713_run import ARTIFACTS, RUN, registered, spec_for


@njit(cache=True)
def check_spawns(pre, after, draws):
    board = np.zeros(16, dtype=np.int8)
    board = spawn(board, draws[0, 0], draws[0, 1])
    board = spawn(board, draws[1, 0], draws[1, 1])
    if not np.array_equal(board, pre[0]):
        return False
    for i, row in enumerate(after):
        board = spawn(row, draws[i + 2, 0], draws[i + 2, 1])
        if not np.array_equal(board, pre[i + 1]):
            return False
    return True


def verified_replay(game, plan, name, slot, seed):
    require(
        game["schema_version"] == 1
        and game["individual_id"] == name
        and game["generation"] == slot
        and game["seed"] == seed,
        "Archived game identity mismatch",
    )
    restored = replay(game, plan["step_cap"])
    rng = np.random.default_rng(seed)
    draws = rng.random((game["step_count"] + 2, 2))
    require(check_spawns(restored[0], restored[1], draws), "Archived spawn order differs")
    require(rng.bit_generator.state == game["spawn_rng_final"], "Archived final RNG differs")
    return restored


def sampled_metrics(group, prepared, weights, targets, stream):
    records = []
    for bucket, heap in enumerate(prepared.heaps):
        for _, slot, seed, positions in sorted(heap, key=lambda row: row[1]):
            for p in positions:
                choices = candidates(p.board)
                mask = choices[2]
                row = {
                    "group": group,
                    "step": p.step,
                    "slot": slot,
                    "seed": seed,
                    "pre_tile_bucket": bucket,
                    "after_tile_bucket": p.after_bucket,
                    "board_ranks": p.board.tolist(),
                    "recorded_action": p.action,
                    "future": p.future,
                    "natural": p.natural,
                    "remaining": p.remaining,
                    "post_legal_n": p.spawned_legal,
                    "legal": np.flatnonzero(mask).tolist(),
                    "rewards": choices[1][mask].tolist(),
                    "models": {"1000": direction_record(p, weights, targets, choices)},
                }
                records.append(row)
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    games = [r for r in records if r["natural"]]
    return {
        "sample_counts": prepared.counts(),
        "actions": action_summary(records, 1000),
        "actions_by_pre_tile": {
            k: action_summary(v, 1000)
            for k, v in by(records, lambda r: r["pre_tile_bucket"]).items()
        },
        "value": value_summary(games, 1000) if games else None,
        "value_by_after_tile": {
            k: value_summary(v, 1000)
            for k, v in by(games, lambda r: r["after_tile_bucket"]).items()
        },
    }


def train_records(plan, spec, source):
    name = spec["id"]
    folder = RUN / name
    identity = checkpoint_identity(plan, spec, source)
    cohort = Cohort()
    samples = [Sample(plan["diagnostic"]) for _ in range(2)]
    lookup = Counter()
    summaries, games, updates, pointers = [], [], [], []
    per_game = []
    previous_random = 0
    last = None
    for ref, row in checkpoint_rows(folder, identity):
        last = row
        require(row["behavior_depth"] == spec["behavior_depth"], "Behavior depth mismatch")
        for offset, entry in enumerate(row["games"]):
            slot = len(games)
            game = entry["game"]
            seed = spec["game_seeds"][slot]
            restored = verified_replay(game, plan, name, slot, seed)
            new_random = entry["random_actions"]
            delta = new_random - previous_random
            require(0 <= delta <= game["step_count"], "Invalid random-action count")
            previous_random = new_random
            pre, after, scores, _, natural = restored
            pre_rows, after_rows, codes = cohort.add(pre, after, scores, natural, delta)
            unique, counts = np.unique(codes, return_counts=True)
            lookup.update(dict(zip(unique.tolist(), counts.tolist(), strict=True)))
            index = slot // 500
            samples[index].add(f"{name}-train-{index}", slot, seed, restored, pre_rows, after_rows)
            per_game.append(float(np.mean(after_rows[:, 1] >= 3)))
            games.append(game)
            pointers.append(
                {
                    "condition": name,
                    "checkpoint": ref["index"],
                    "offset": offset,
                    "game": slot + 1,
                    "steps": entry["cumulative_steps"],
                    "score": game["score"],
                    "max_tile": game["max_tile"],
                }
            )
            if len(games) % 100 == 0:
                summaries.append({"last_game": len(games), **small_summary(games[-100:])})
        for entry in row["updates"]:
            require(
                entry["update"] == len(updates) + 1
                and entry["step"] == plan["warmup"] + len(updates) * plan["update_every"],
                "Archive update sequence differs",
            )
            updates.append(entry)
        learner = row["learner"]
        active = row["active"]
        active_steps = len(unbinary(active["tape"])) if active is not None else 0
        require(
            learner["steps"] == cohort.moves + active_steps
            and learner["updates"] == len(updates)
            and learner["syncs"] == len(updates) // plan["sync_every"]
            and learner["replay"]["size"] == min(plan["capacity"], cohort.moves + active_steps)
            and row["batch_tiles"]["sampled"] == plan["batch"] * len(updates),
            "Replay/update counters differ",
        )
    require(
        len(games) == len(spec["game_seeds"]) == 1000 and last["active"] is None,
        "Incomplete training checkpoint chain",
    )
    weights, model_hash = final_parameters(RUN, plan, spec, source)
    require(checksum(unbinary(last["learner"]["online"])) == model_hash, "Final online mismatch")
    target = unpack(unbinary(last["learner"]["target"]))
    ring = Replay(plan["capacity"])
    ring.restore(last["learner"]["replay"])
    ranks = ring.data[: ring.size, 0].max(axis=1)
    high = [p for p in pointers if p["max_tile"] >= 1024]
    peaks = max(p["max_tile"] for p in pointers)
    representative = {
        "early": max(pointers[:100], key=lambda r: r["score"]),
        "late": max(pointers[-100:], key=lambda r: r["score"]),
        "best": max(pointers, key=lambda r: r["score"]),
        "tile": next(p for p in pointers if p["max_tile"] == peaks),
    }
    results = {
        "condition": name,
        "depth": spec["behavior_depth"],
        "archive": small_summary(games),
        "training": cohort.export(),
        "per_game_high_fraction": per_game,
        "hundred_game_blocks": summaries,
        "td": update_summary(updates),
        "batch_tiles": last["batch_tiles"],
        "final_buffer": {
            "size": ring.size,
            "high": int(np.count_nonzero(ranks >= 10)),
            "top": int(np.count_nonzero(ranks >= 11)),
        },
        "syncs": last["learner"]["syncs"],
        "model_sha256": model_hash,
        "weight_distance": last["weight_l2_from_initial"],
        "training_action_ms_per_move": last["action_ns"] / cohort.moves / 1e6,
        "choice_counts": {
            "random": previous_random,
            "greedy": cohort.moves - previous_random,
        },
        "high_tiles": high,
        "representative": representative,
        "training_checkpoints": ref["index"] + 1,
        "training_index": [[p["checkpoint"], p["offset"]] for p in pointers],
    }
    return results, lookup, samples, weights, target


def evaluation(plan, name, model, idx, lookups, starts, stream):
    folder = RUN / "evaluation" / name
    collection = layout(RUN / "evaluation", name)
    seeds = plan["evaluation_seeds"]
    require(collection == [(slot, 0) for slot in range(len(seeds))], "Evaluation layout differs")
    result, _, _, weights, targets = model
    cohort, sample = Cohort(), Sample(plan["diagnostic"])
    coverage = [Coverage() for _ in lookups]
    games, timings, high = [], [], []
    nodes = leaves = 0
    for slot, seed in enumerate(seeds):
        row = pair(folder, slot, 0)
        require(row["model_sha256"] == result["model_sha256"], "Evaluated weight differs")
        game = row["game"]
        restored = verified_replay(game, plan, name, slot, seed)
        board = game["start"]["board"]
        require(starts.setdefault(seed, board) == board, "Common seed start differs")
        require(
            row["tie_rng_final"] == np.random.default_rng(seed + 2**40).bit_generator.state,
            "Frozen Neural-2 consumed the tie RNG",
        )
        pre, after, scores, _, natural = restored
        pre_rows, after_rows, codes = cohort.add(pre, after, scores, natural, None)
        sample.add(f"{name}-eval", slot, seed, restored, pre_rows, after_rows)
        for tracker, lookup in zip(coverage, lookups, strict=True):
            tracker.add(after_rows, codes, lookup, plan["diagnostic"]["low_training_count_max"])
        timing = decode_timing(row)
        require(len(timing) == game["step_count"] and np.all(timing > 0), "Inference tape differs")
        timings.append(timing)
        nodes += row["nodes"]
        leaves += row["leaves"]
        games.append(game)
        if game["max_tile"] >= 2048:
            high.append(
                {
                    "condition": name,
                    "slot": slot,
                    "max_tile": game["max_tile"],
                    "score": game["score"],
                }
            )
    measured = small_summary(games)
    inference = np.concatenate(timings)
    best = max(enumerate(games), key=lambda row: row[1]["score"])
    return {
        **measured,
        "depth": 2,
        "scores": [g["score"] for g in games],
        "reached_flags": {
            str(tile): [int(g["max_tile"] >= tile) for g in games] for tile in (2048, 4096)
        },
        "mean_inference_ms": float(inference.mean() / 1e6),
        "p95_inference_ms": float(np.percentile(inference, 95) / 1e6),
        "nodes": nodes,
        "mean_nodes": nodes / measured["steps"],
        "neural_leaves": leaves,
        "visits": cohort.export(),
        "coverage_same_arm": coverage[idx].export(),
        "coverage_paired_other_arm": coverage[1 - idx].export(),
        "sample_diagnosis": sampled_metrics(f"{name}-eval", sample, weights, targets, stream),
        "high_tiles": high,
        "best": {
            "condition": name,
            "slot": best[0],
            "max_tile": best[1]["max_tile"],
            "score": best[1]["score"],
        },
    }


def contrast(plan, series, games):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    indices = rng.integers(games, size=(plan["bootstrap_draws"], games))
    shared = np.mean([np.asarray(b) - np.asarray(a) for a, b in series], axis=0)
    effects = [paired_delta(a, b, indices) for a, b in series]
    differences = np.array([row["mean_difference"] for row in effects])
    mid = differences.mean()
    radius = 4.302652729911275 * differences.std(ddof=1) / np.sqrt(len(effects))
    return {
        "by_pair": effects,
        "paired_shared_seed": paired_delta(np.zeros(games), shared, indices),
        "independent_three_pairs_t95": [float(mid - radius), float(mid + radius)],
    }


def main():
    plan, source = registered()
    final = pair(RUN / "final", 0, 0)
    selected = pair(RUN / "selected", 0, 0)
    require(
        final and selected and final["source"] == source and final["models"] == selected["models"],
        "Study evaluation selection differs",
    )
    starts, learning, tested, groups = {}, {}, {}, []
    with gzip.open(ARTIFACTS / "sampled-diagnosis.jsonl.gz", "xt", encoding="utf-8") as stream:
        for template in plan["pairs"]:
            group = [spec_for(template, d) for d in (1, 2)]
            groups.append([r["id"] for r in group])
            fit = [train_records(plan, spec, source) for spec in group]
            lookups = [m[1] for m in fit]
            for idx, (name, model) in enumerate(zip(groups[-1], fit, strict=True)):
                record, _, samples, weights, target = model
                require(final["models"][name] == record["model_sha256"], "Selection differs")
                record["training_diagnosis"] = [
                    sampled_metrics(f"{name}-train-{i}", p, weights, target, stream)
                    for i, p in enumerate(samples)
                ]
                record["profile"] = final["train"][name]
                tested[name] = evaluation(plan, name, model, idx, lookups, starts, stream)
                tested[name]["profile"] = final["evaluation"][name]
                learning[name] = record
                print(f"{name}: audited 1000 training + 200 evaluation", flush=True)
    eval_n = len(plan["evaluation_seeds"])
    result = {
        "source": source,
        "groups": groups,
        "training": learning,
        "evaluation": tested,
        "training_games_verified": sum(row["archive"]["games"] for row in learning.values()),
        "evaluation_games_verified": sum(row["games"] for row in tested.values()),
        "shared_initial_boards": len(starts),
        "score": contrast(
            plan, [(tested[a]["scores"], tested[b]["scores"]) for a, b in groups], eval_n
        ),
    }
    for tile in ("2048", "4096"):
        result[tile] = contrast(
            plan,
            [
                (tested[a]["reached_flags"][tile], tested[b]["reached_flags"][tile])
                for a, b in groups
            ],
            eval_n,
        )
    require(
        result["training_games_verified"] == 6000
        and result["evaluation_games_verified"] == 1200
        and result["shared_initial_boards"] == eval_n,
        "Archive completeness mismatch",
    )
    write_json(ARTIFACTS / "results.json", result)
    write_json(
        ARTIFACTS / "evaluation-seed-use.json",
        {
            "schema_version": 1,
            "seeds": plan["evaluation_seeds"],
            "exploratory_diagnosis": True,
            "future_unseen_confirmatory_eligible": False,
            "evaluation_results_locked_first": True,
        },
    )


if __name__ == "__main__":
    main()
