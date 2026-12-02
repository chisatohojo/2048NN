"""Audit each continued and evaluated Phase 7.14 trajectory and aggregate paired endpoints."""

import numpy as np

from learning_2048.afterstate.game import decode_timing, unbinary
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import layout, pair
from scripts.analyze_phase710 import small_summary, update_summary
from scripts.analyze_phase713 import contrast, verified_replay
from scripts.phase70_support import write_json
from scripts.phase710_config import require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase712_replay import Cohort
from scripts.phase714_config import ARTIFACTS, RUN, condition, parent, registered


def continued(plan, spec, source, before, final):
    name = spec["id"]
    identity = checkpoint_identity(plan, spec, source)
    games, updates, index, high = [], [], [], []
    cohort = Cohort()
    last = None
    steps0 = before["steps"]
    updates0 = before["updates"]
    random = 0
    for ref, row in checkpoint_rows(RUN / name, identity):
        last = row
        require(
            row["parent_sha256"] == spec["parent_sha256"]
            and row["td_depth"] == spec["td_depth"]
            and row["behavior_depth"] == 2,
            "Continuation identity differs",
        )
        for offset, entry in enumerate(row["games"]):
            slot = len(games)
            game = entry["game"]
            pre, after, scores, _, natural = verified_replay(
                game, plan, name, slot, spec["game_seeds"][slot]
            )
            delta = entry["random_actions"] - random
            require(0 <= delta <= len(after), "Random action count differs")
            cohort.add(pre, after, scores, natural, delta)
            random = entry["random_actions"]
            games.append(game)
            index.append([ref["index"], offset])
            if game["max_tile"] >= 1024:
                high.append(
                    {
                        "condition": name,
                        "game": slot + 1,
                        "max_tile": game["max_tile"],
                        "score": game["score"],
                    }
                )
        for update in row["updates"]:
            require(
                update["update"] == updates0 + len(updates) + 1
                and update["step"]
                == plan["warmup"] + (update["update"] - 1) * plan["update_every"],
                "Continued update cadence changed",
            )
            updates.append(update)
        active = len(unbinary(row["active"]["tape"])) if row["active"] is not None else 0
        require(
            row["learner"]["steps"] == steps0 + cohort.moves + active
            and row["learner"]["updates"] == updates0 + len(updates)
            and row["batch_tiles"]["sampled"] == len(updates) * plan["batch"],
            "Saved counters differ",
        )
    require(
        len(games) == 500
        and last["active"] is None
        and checksum(unbinary(last["learner"]["online"])) == final["models"][name],
        "Incomplete continuation",
    )
    best = max(range(len(games)), key=lambda i: games[i]["score"])
    return {
        "condition": name,
        "depth": spec["td_depth"],
        "archive": small_summary(games),
        "visits": cohort.export(),
        "batches": last["batch_tiles"],
        "td": update_summary(updates),
        "negative_values": sum(u["negative_values"] for u in updates),
        "negative_targets": sum(u["negative_targets"] for u in updates),
        "branches": sum((u["branches"] or 0) for u in updates),
        "leaves": sum((u["leaves"] or 0) for u in updates),
        "weight_l2_from_parent": last["weight_l2_from_initial"],
        "training_index": index,
        "high_tiles": high,
        "best": {
            "condition": name,
            "game": best + 1,
            "max_tile": games[best]["max_tile"],
            "score": games[best]["score"],
        },
        "hundred_game_blocks": [
            {"last_game": i + 100, **small_summary(games[i : i + 100])} for i in range(0, 500, 100)
        ],
        "profile": final["train"][name],
    }


def evaluated(plan, name, final, starts):
    seeds = plan["evaluation_seeds"]
    keys = layout(RUN / "evaluation", name)
    require(keys == [(i, 0) for i in range(200)], "Evaluation layout differs")
    times, games, high = [], [], []
    nodes = 0
    for slot, seed in enumerate(seeds):
        row = pair(RUN / "evaluation" / name, slot, 0)
        require(row["model_sha256"] == final["models"][name], "Evaluation weights differ")
        game = row["game"]
        verified_replay(game, plan, name, slot, seed)
        board = game["start"]["board"]
        require(starts.setdefault(seed, board) == board, "Independent common seed start differs")
        require(
            row["tie_rng_final"] == np.random.default_rng(seed + 2**40).bit_generator.state,
            "Fixed policy consumed tie RNG",
        )
        timing = decode_timing(row)
        require(len(timing) == game["step_count"] and np.all(timing > 0), "Invalid timing tape")
        times.append(timing)
        nodes += row["nodes"]
        games.append(game)
        if game["max_tile"] >= 2048:
            high.append(
                {
                    "condition": name,
                    "slot": slot,
                    "score": game["score"],
                    "max_tile": game["max_tile"],
                }
            )
    timing = np.concatenate(times)
    best = max(range(200), key=lambda i: games[i]["score"])
    return {
        **small_summary(games),
        "scores": [g["score"] for g in games],
        "outcomes": {str(t): [int(g["max_tile"] >= t) for g in games] for t in (2048, 4096)},
        "mean_inference_ms": float(timing.mean() / 1e6),
        "p95_inference_ms": float(np.percentile(timing, 95) / 1e6),
        "nodes": nodes,
        "mean_nodes": nodes / len(timing),
        "high_tiles": high,
        "best": {
            "condition": name,
            "slot": best,
            "score": games[best]["score"],
            "max_tile": games[best]["max_tile"],
        },
        "profile": final["evaluation"][name],
    }


def main():
    plan, source = registered()
    final = pair(RUN / "final", 0, 0)
    require(final["source"] == source and len(final["models"]) == 12, "Uncertified final")
    require(final["models"] == pair(RUN / "selected", 0, 0)["models"], "Model selection changed")
    starts, training, evaluation, groups = {}, {}, {}, []
    for template in plan["pairs"]:
        source_state = parent(template["parents"]["2"])["learner"]
        names = []
        for depth in (1, 2):
            spec = condition(template, depth)
            name = spec["id"]
            names.append(name)
            training[name] = continued(plan, spec, source, source_state, final)
        names.extend(f"frozen-{i}-{template['pair']}" for i in (1, 2))
        groups.append(names)
        for name in names:
            evaluation[name] = evaluated(plan, name, final, starts)
        print("Verified pair", template["pair"], flush=True)
    comparisons = {}
    for label, a, b in (
        ("D_minus_C", 0, 1),
        ("D_minus_A", 2, 1),
        ("D_minus_B", 3, 1),
        ("C_minus_B", 3, 0),
    ):
        comparisons[label] = {}
        for key in ("score", "2048", "4096"):

            def inputs(name, measure=key):
                row = evaluation[name]
                return row["scores"] if measure == "score" else row["outcomes"][measure]

            comparisons[label][key] = contrast(
                plan, [(inputs(group[a]), inputs(group[b])) for group in groups], 200
            )
    require(
        len(starts) == 200
        and sum(t["archive"]["games"] for t in training.values()) == 3000
        and sum(r["games"] for r in evaluation.values()) == 2400,
        "Replay completeness differs",
    )
    write_json(
        ARTIFACTS / "results.json",
        {
            "source": source,
            "training": training,
            "evaluation": evaluation,
            "groups": groups,
            "replayed_training_games": 3000,
            "replayed_evaluation_games": 2400,
            "initial_boards": len(starts),
            "comparisons": comparisons,
        },
    )


if __name__ == "__main__":
    main()
