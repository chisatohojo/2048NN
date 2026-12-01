"""Read and replay every sealed game, then compare paired evaluation seeds."""

import json
from statistics import mean, stdev

import numpy as np

from learning_2048.afterstate.game import decode_timing, unbinary
from learning_2048.afterstate.value import checksum, unpack
from learning_2048.gen2.game import replay
from learning_2048.gen2.live_archive import layout, pair
from scripts.analyze_phase710 import small_summary, update_summary
from scripts.phase70_support import write_json
from scripts.phase75_analyze import paired_delta
from scripts.phase613r_store import sha
from scripts.phase710_config import require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase711_run import ARTIFACTS, ROOT, RUN, registered


def training(plan, source, spec):
    name = spec["id"]
    directory = RUN / name
    identity = checkpoint_identity(plan, spec, source)
    games, updates, blocks = [], [], []
    latest = None
    training_high = None
    middle = None
    high_tiles = []
    for ref, row in checkpoint_rows(directory, identity):
        latest = row["learner"]
        block_games = []
        for record in row["games"]:
            game = record["game"]
            slot = len(games)
            require(
                game["seed"] == spec["game_seeds"][slot]
                and game["generation"] == slot
                and game["individual_id"] == name,
                "Training game seed or identity differs",
            )
            replay(game, plan["step_cap"])
            games.append(game)
            block_games.append(game)
            pointer = {
                "condition": name,
                "checkpoint": ref["index"],
                "offset": len(block_games) - 1,
                "game": slot + 1,
                "steps": record["cumulative_steps"],
                "score": game["score"],
                "max_tile": game["max_tile"],
            }
            if training_high is None or game["score"] > training_high["score"]:
                training_high = pointer
            if game["max_tile"] >= 2048:
                high_tiles.append(pointer)
            if 450 <= slot < 500 and (middle is None or game["score"] > middle["score"]):
                middle = pointer
        for item in row["updates"]:
            index = len(updates)
            require(
                item["update"] == index + 1
                and item["step"] == plan["warmup"] + index * plan["update_every"],
                "Training update cadence differs",
            )
            updates.append(item)
        blocks.append(
            {
                "checkpoint": ref["index"],
                "completed_games": row["complete_games"],
                "steps": latest["steps"],
                "random_actions": latest["random_actions"],
                "buffer_size": latest["replay"]["size"],
                "syncs": latest["syncs"],
                "weight_l2_from_initial": row["weight_l2_from_initial"],
                "game_metrics": small_summary(block_games) if block_games else None,
                "td": update_summary(row["updates"]),
            }
        )
        require(
            latest["updates"] == len(updates)
            and latest["syncs"] == len(updates) // plan["sync_every"]
            and latest["replay"]["size"] == min(plan["capacity"], latest["steps"]),
            "Recorded training counters differ",
        )
        if len(games) % 250 == 0:
            print(f"audited {name} training={len(games)}", flush=True)
    models = {}
    for index, stage in enumerate(("initial", "final")):
        item = pair(directory / "models", index, 0)
        if item is not None:
            raw = unbinary(item["weights"])
            unpack(raw)
            require(
                item["identity"] == identity and checksum(raw) == item["sha256"],
                "Training model identity differs",
            )
            models[stage] = item["sha256"]
    if "final" in models:
        require(
            len(games) == len(spec["game_seeds"])
            and models["final"] == sha(unbinary(latest["online"]))
            and blocks[-1]["steps"] == sum(game["step_count"] for game in games),
            "Final model/archive boundary mismatch",
        )
    return {
        "condition": name,
        "models": models,
        "archive": small_summary(games) if games else None,
        "blocks": blocks,
        "td": update_summary(updates),
        "highest_game": training_high,
        "middle_game": middle,
        "high_tiles": high_tiles,
        "hundred_game_blocks": [
            {"last_game": min(i + 100, len(games)), **small_summary(games[i : i + 100])}
            for i in range(0, len(games), 100)
        ],
    }


def evaluation(plan, selected):
    outcomes, scores, starts = {}, {}, {}
    highest, high_tiles = None, []
    for name, model_hash in selected.items():
        folder = RUN / "evaluation"
        keys = layout(folder, name)
        require(keys == [(slot, 0) for slot in range(len(keys))], "Evaluation game gap")
        records, durations = [], []
        nodes = leaves = 0
        for slot, _ in keys:
            row = pair(folder / name, slot, 0)
            game = row["game"]
            seed = plan["evaluation_seeds"][slot]
            require(
                game["seed"] == seed
                and game["individual_id"] == name
                and game["generation"] == slot
                and row["model_sha256"] == model_hash,
                "Independent game identity differs",
            )
            replay(game, plan["step_cap"])
            start = game["start"]["board"]
            require(starts.setdefault(seed, start) == start, "Unpaired starting board")
            timing = decode_timing(row)
            require(len(timing) == game["step_count"] and np.all(timing > 0), "Invalid timing tape")
            records.append(game)
            if game["max_tile"] >= 2048:
                high_tiles.append(
                    {
                        "condition": name,
                        "slot": slot,
                        "score": game["score"],
                        "max_tile": game["max_tile"],
                    }
                )
            durations.append(timing)
            nodes += row["nodes"]
            leaves = None if row["leaves"] is None else leaves + row["leaves"]
        if records:
            times = np.concatenate(durations)
            outcomes[name] = {
                **small_summary(records),
                "model_sha256": model_hash,
                "mean_inference_ms": float(times.mean() / 1e6),
                "p95_inference_ms": float(np.percentile(times, 95) / 1e6),
                "nodes": nodes,
                "mean_nodes": nodes / len(times),
                "neural_leaves": leaves if name.startswith("phase711-neural-") else None,
            }
            scores[name] = {
                "score": [game["score"] for game in records],
                **{
                    str(tile): [int(game["max_tile"] >= tile) for game in records]
                    for tile in (2048, 4096)
                },
            }
            slot, best = max(enumerate(records), key=lambda entry: entry[1]["score"])
            if highest is None or best["score"] > highest["score"]:
                highest = {"condition": name, "slot": slot, "score": best["score"]}
        print(f"audited {name} independent={len(records)}", flush=True)
    return outcomes, scores, highest, len(starts), high_tiles


def comparisons(plan, scores):
    n = len(plan["evaluation_seeds"])
    rng = np.random.default_rng(plan["bootstrap_seed"])
    indices = rng.integers(n, size=(plan["bootstrap_draws"], n))
    results = {}
    for label, before, after in (
        ("scale_depth2", "1000-2", "5000-2"),
        ("scale_depth1", "1000-1", "5000-1"),
        ("depth_1000", "1000-1", "1000-2"),
        ("depth_5000", "5000-1", "5000-2"),
    ):
        left, right = [], []
        by_lineage = []
        for spec in plan["lineages"]:
            name = spec["id"]
            a, b = (scores[f"{name}-{stage}"]["score"] for stage in (before, after))
            left.append(a)
            right.append(b)
            by_lineage.append({"id": name, **paired_delta(a, b, indices)})
        points = [row["mean_difference"] for row in by_lineage]
        center = mean(points)
        radius = 4.302652729911275 * stdev(points) / np.sqrt(3)
        results[label] = {
            "by_lineage": by_lineage,
            "shared_seed_bootstrap": paired_delta(
                np.mean(left, axis=0), np.mean(right, axis=0), indices
            ),
            "training_lineage_t95": [center - radius, center + radius],
            "lineage_point_range": [min(points), max(points)],
        }
    return results


def tile_differences(plan, scores):
    n = len(plan["evaluation_seeds"])
    indices = np.random.default_rng(plan["bootstrap_seed"]).integers(
        n, size=(plan["bootstrap_draws"], n)
    )
    result = {}
    for tile in ("2048", "4096"):
        before, after = [], []
        for lineage in plan["lineages"]:
            name = lineage["id"]
            before.append(scores[f"{name}-1000-2"][tile])
            after.append(scores[f"{name}-5000-2"][tile])
        result[tile] = {
            "by_lineage": [paired_delta(a, b, indices) for a, b in zip(before, after, strict=True)],
            "shared_seed_bootstrap": paired_delta(
                np.mean(before, axis=0), np.mean(after, axis=0), indices
            ),
        }
    return result


def main():
    plan, source = registered()
    profiles = [json.loads(path.read_bytes()) for path in sorted(ROOT.glob("segment-*.json"))]
    train = [training(plan, source, spec) for spec in plan["lineages"]]
    selected = pair(RUN / "selected", 0, 0)
    final = pair(RUN / "final", 0, 0)
    outcomes, scores, best, distinct, high_tiles = evaluation(
        plan, selected["models"] if selected else {}
    )
    games = sum(row["archive"]["games"] for row in train if row["archive"])
    evaluated = sum(row["games"] for row in outcomes.values())
    primary = {}
    if final:
        require(
            final["source"] == source
            and final["models"] == selected["models"]
            and len(outcomes) == 18
            and all(len(row["score"]) == 200 for row in scores.values())
            and distinct == 200
            and games == final["train_games"] == 15000
            and evaluated == final["evaluation_games"] == 3600,
            "Formal archive is incomplete",
        )
        primary = comparisons(plan, scores)
    output = {
        "schema_version": 1,
        "source_commit": source,
        "complete": final is not None,
        "verified_training_games": games,
        "verified_evaluation_games": evaluated,
        "checked_independent_seed_starts": distinct,
        "training": train,
        "evaluation": outcomes,
        "paired_score_arrays": scores,
        "primary": primary,
        "paired_high_tiles": tile_differences(plan, scores) if final else {},
        "independent_high_tiles": high_tiles,
        "highest_independent": best,
        "profiles": profiles,
    }
    write_json(ARTIFACTS / "results.json", output)


if __name__ == "__main__":
    main()
