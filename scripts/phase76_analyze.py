"""Audit all saved games and compare the three registered evolution lineages."""

import json
from collections import Counter
from pathlib import Path
from statistics import correlation, mean, median, stdev

import numpy as np

from learning_2048.gen2.evolution import Individual
from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.network import Policy
from learning_2048.gen2.replay import decode_game, require
from learning_2048.rules import move
from scripts.phase70_support import write_json
from scripts.phase75_analyze import archive_performance, independent, training
from scripts.phase75_run import RUN as PRIOR_RUN
from scripts.phase76_run import ARTIFACTS, PROBES, ROOT, RUN_IDS, RUNS, lineage_plan, load_plan
from scripts.phase613r_store import encode, sha


def read_probes():
    data = json.loads(PROBES.read_bytes())
    prior = pair(PRIOR_RUN / "games" / "00000", 0, 0)
    require(
        prior["id"] == data["source_game"]
        and sha(encode(prior["game"])) == data["source_game_sha256"]
        and data["schema_version"] == 1
        and data["role"] == "diagnostic_only",
        "Diagnostic probe source mismatch",
    )
    frames = decode_game(prior["game"], 12000)
    require([x["step"] for x in data["probes"]] == list(range(0, 65, 4)), "Invalid probe schedule")
    probes = []
    corrections = []
    for item in data["probes"]:
        board = tuple(item["board"])
        legal = [move(board, action)[2] for action in range(4)]
        require(
            frames[item["step"]]["board"] == list(board) and any(legal),
            "Probe board does not match its recorded game",
        )
        if legal != item["legal"]:
            # The export passed a JSON list into rules.move(), which compares its
            # tuple output against the input to decide if a move changed the board.
            exported = [move(item["board"], action)[2] for action in range(4)]
            require(item["legal"] == exported, "Unexpected probe mask discrepancy")
            corrections.append(
                {"step": item["step"], "exported": item["legal"], "recomputed": legal}
            )
        probes.append((board, legal))
    return probes, corrections


def action_profile(person, probes):
    policy = Policy(person.genome)
    return [policy.choose(board, legal) for board, legal in probes]


def disagreement(profiles):
    choices = np.asarray(profiles)
    low, high = np.triu_indices(len(profiles), 1)
    return float(np.mean(choices[low] != choices[high]))


def compare_summary(rows):
    """Summarize estimates across lineages without treating their shared seeds as lineages."""
    values = [row["score"]["mean_difference"] for row in rows]
    intervals = [row["score"]["interval_95"] for row in rows]
    return {
        "lineages": len(rows),
        "positive": sum(x > 0 for x in values),
        "negative": sum(x < 0 for x in values),
        "zero": sum(x == 0 for x in values),
        "intervals_entirely_positive": sum(low > 0 for low, _ in intervals),
        "intervals_entirely_negative": sum(high < 0 for _, high in intervals),
        "mean_difference": mean(values),
        "median_difference": median(values),
        "difference_range": [min(values), max(values)],
        "lineage_sd": stdev(values),
        "mean_relative_improvement": mean(row["relative_improvement"] for row in rows),
        "game_seeds_per_lineage": rows[0]["score"]["pairs"],
    }


def apply_common_probes(root, plan, growth, evaluated, probes):
    by_role = Counter()
    used_seeds = set()
    best_people = {row["generation"]: row["individual_id"] for row in evaluated["champions"]}
    selected_actions = {}
    for row in growth["generations"]:
        g = row["generation"]
        state = pair(root / "populations", g, 0)
        people = [Individual.restore(p) for p in state["population"]]
        if g == 0:
            require(
                [person.seed for person in people] == plan["initialization_draws"],
                "Unexpected initial population draws",
            )
        profiles = [action_profile(person, probes) for person in people]
        for person, profile in zip(people, profiles, strict=True):
            if person.seed is not None:
                require(person.seed not in used_seeds, "Individual seed repeated")
                used_seeds.add(person.seed)
            if person.id == best_people.get(g):
                selected_actions[str(g)] = profile
            by_role[person.operation] += 1
        diag = row["diversity"]
        diag["own_first_game_probe_action_disagreement"] = diag["fixed_board_action_disagreement"]
        diag["fixed_board_action_disagreement"] = disagreement(profiles)
        diag["fixed_boards"] = len(probes)
    require(
        by_role == {"initial": 32, "elite": 99, "mutation": 2871, "immigrant": 198}, "Role count"
    )
    growth["fixed_board_source"] = PROBES.as_posix()
    return selected_actions, used_seeds


def seed_boards(root, seeds):
    return [
        pair(root / "independent" / "00000", 0, slot)["game"]["start"]["board"]
        for slot in range(len(seeds))
    ]


def diagnostics(growth):
    gens = growth["generations"]
    early, late = gens[:10], gens[-10:]
    last = gens[-1]["diversity"]
    first = gens[0]["diversity"]

    def ranked(what):
        scores = [r["mean_score"] for r in gens]
        values = [r["diversity"][what] for r in gens]
        return correlation(scores, values, method="ranked")

    return {
        "early_10_mean_score": mean(row["mean_score"] for row in early),
        "late_10_mean_score": mean(row["mean_score"] for row in late),
        "largest_generation_mean": max([row["mean_score"], row["generation"]] for row in gens),
        "early_10_mean_moves": mean(row["mean_moves"] for row in early),
        "late_10_mean_moves": mean(row["mean_moves"] for row in late),
        "action_disagreement": [d["fixed_board_action_disagreement"] for d in (first, last)],
        "mean_l2": [d["mean_l2_distance"] for d in (first, last)],
        "final_unique_weights": last["unique_genome_hashes"],
        "minimum_unique_weights": min(row["diversity"]["unique_genome_hashes"] for row in gens),
        "final_founder_counts": last["founder_descendants"],
        "final_founder_share": last["max_founder_share"],
        "final_hhi": last["founder_share_square_sum"],
        "final_elite": last["elite"],
        "distinct_parent_range": [
            min(row["diversity"]["distinct_mutation_parents"] for row in gens[1:]),
            max(row["diversity"]["distinct_mutation_parents"] for row in gens[1:]),
        ],
        "average_selection_scores_by_role": {
            key: mean(row["diversity"]["scores_by_origin"][key]["mean_score"] for row in gens[1:])
            for key in ("elite", "mutation", "immigrant")
        },
        "exploratory_rank_correlation_score_vs_action": ranked("fixed_board_action_disagreement"),
        "exploratory_rank_correlation_score_vs_founder": ranked("max_founder_share"),
    }


def main():
    plan = load_plan()
    final = pair(ROOT / "study-final", 0, 0)
    frozen = pair(ROOT / "all-champions", 0, 0)
    require(final is not None and frozen is not None, "Study is incomplete")
    probes, corrections = read_probes()
    print(f"Validated {len(probes)} fixed boards; corrected {len(corrections)} masks", flush=True)
    comparisons, profiles = [], {}
    initial_boards = None
    all_policy_seeds = set()
    for run_id in RUN_IDS:
        per_run = lineage_plan(plan, run_id)
        root = RUNS / run_id
        out = ARTIFACTS / run_id
        out.mkdir(exist_ok=True)
        local = pair(root / "study-final", 0, 0)
        require(
            local == final["lineages"][run_id]
            and local["champions_sha256"] == frozen["champions_sha256"][run_id],
            "Lineage does not match study final",
        )
        print(f"Auditing {run_id}", flush=True)
        growth = training(root, per_run)
        require(local["training_sha256"] == growth["training_sha256"], "Training digest mismatch")
        evaluated = independent(root, per_run)
        tested_boards = seed_boards(root, plan["independent_seeds"])
        if initial_boards is None:
            initial_boards = tested_boards
        else:
            require(tested_boards == initial_boards, "Inter-lineage common seed board mismatch")
        profiles[run_id], seeds = apply_common_probes(root, per_run, growth, evaluated, probes)
        require(all_policy_seeds.isdisjoint(seeds), "Individual seed reused in another lineage")
        all_policy_seeds.update(seeds)
        primary = next(x for x in evaluated["comparison"] if x["primary"])
        heads = evaluated["champions"]
        comparison = {
            "run_id": run_id,
            "initial": heads[0]["mean_score"],
            "final": heads[-1]["mean_score"],
            "relative_improvement": primary["score"]["mean_difference"] / heads[0]["mean_score"],
            **primary,
            "training_games": sum(r["games"] for r in growth["generations"]),
            "training_steps": sum(r["steps"] for r in growth["generations"]),
            "transitions": growth["transitions_verified"],
            "training_natural_ends": sum(r["natural_ends"] for r in growth["generations"]),
            "training_caps": sum(r["step_caps"] for r in growth["generations"]),
            "independent_games": sum(r["games"] for r in heads),
            "independent_steps": sum(r["steps"] for r in heads),
            "training_best_record": growth["score_and_tile_records"]["score"][-1],
            "training_top_tile_record": growth["score_and_tile_records"]["tile"][-1],
            "highest_independent_score": max(r["best_score"] for r in heads),
            "highest_independent_tile": max(r["max_tile"] for r in heads),
            "diversity": diagnostics(growth),
        }
        comparisons.append(comparison)
        write_json(out / "growth.json", growth)
        write_json(out / "independent.json", evaluated)
        write_json(out / "archive-performance.json", archive_performance(root, per_run, growth))
    inter_lineage_actions = []
    for index, left in enumerate(RUN_IDS):
        for right in RUN_IDS[index + 1 :]:
            inter_lineage_actions.append(
                {
                    "left": left,
                    "right": right,
                    "initial": disagreement([profiles[left]["0"], profiles[right]["0"]]),
                    "final": disagreement([profiles[left]["99"], profiles[right]["99"]]),
                }
            )
    write_json(
        ARTIFACTS / "comparison.json",
        {
            "schema_version": 1,
            "lineages": comparisons,
            "summary": compare_summary(comparisons),
            "shared_seed_initial_boards_verified": len(initial_boards),
            "probe_mask_export_corrections": corrections,
            "unique_individual_rng_seeds": len(all_policy_seeds),
            "shared_probe_directions": profiles,
            "inter_lineage_probe_action_disagreement": inter_lineage_actions,
            "phase75_reference": prior_reference(),
        },
    )


def prior_reference():
    path = Path("artifacts/phase75/independent.json")
    previous = json.loads(path.read_bytes())
    primary = next(row for row in previous["comparison"] if row["primary"])
    heads = previous["champions"]
    return {"initial": heads[0]["mean_score"], "final": heads[-1]["mean_score"], **primary}


if __name__ == "__main__":
    main()
