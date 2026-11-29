"""Replay the matched study and compare independent scores and founder trajectories."""

import json
import math
from collections import Counter
from hashlib import sha256
from statistics import mean
from unittest.mock import patch

from learning_2048.gen2.evolution import Individual, new_rng
from learning_2048.gen2.lineage_cap import FOUNDER_CAP, CapSelection
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.sweep_archive import game_folder
from scripts import phase75_analyze
from scripts.phase70_support import write_json
from scripts.phase75_analyze import TILES, paired_delta, summary
from scripts.phase76_analyze import action_profile, compare_summary, disagreement, read_probes
from scripts.phase76_run import ARTIFACTS as PRIOR_RESULTS
from scripts.phase76_run import load_plan as load_control
from scripts.phase77_run import (
    ARTIFACTS,
    CONTROL_RUNS,
    ROLES,
    ROOT,
    RUN_IDS,
    RUNS,
    champions,
    check_evaluation,
    intervention_plan,
    load_plan,
    matched_initial,
)
from scripts.phase613r_store import encode, sha


class AuditSelection(CapSelection):
    def __init__(self):
        super().__init__()
        self.transitions = {}

    def __call__(self, population, assessments, rng):
        children = super().__call__(population, assessments, rng)
        self.transitions[children[0].generation] = self.metadata
        return children


def independent(root, control, plan, indices):
    selected, _ = champions(root, control)
    require(pair(root / "champions", 0, 0) == selected, "Frozen evaluation champions changed")
    stages, metrics, per_seed = [], {}, {}
    digest = sha256()
    initial = None
    seeds = plan["independent_seeds"]
    directory = root / "independent"
    require(sorted(p.name for p in directory.iterdir()) == sorted(ROLES), "Unexpected roles")
    for index, info in enumerate(selected["champions"]):
        role = info["role"]
        require(layout(directory, role) == [(index, n) for n in range(len(seeds))], "Role gap")
        games, boards = [], []
        for slot, seed in enumerate(seeds):
            row = pair(directory / role, index, slot)
            check_evaluation(row, info, slot, seed)
            game = row["game"]
            boards.append(decode_game(game, plan["step_cap"])[0]["board"])
            digest.update(encode(game))
            games.append(game)
        if initial is None:
            initial = boards
        else:
            require(initial == boards, "Matched seed initial boards differ")
        stages.append({**info, **summary(games, TILES[:-1])})
        per_seed[role] = [
            {k: row[k] for k in ("score", "max_tile", "step_count", "end_reason")} for row in games
        ]
        metrics[role] = {
            "score": [g["score"] for g in games],
            "log1p_score": [math.log1p(g["score"]) for g in games],
            "moves": [g["step_count"] for g in games],
            **{f"reach_{tile}": [g["max_tile"] >= tile for g in games] for tile in TILES[:-1]},
        }
    final = pair(root / "study-final", 0, 0)
    require(
        final["independent_sha256"] == digest.hexdigest()
        and final["champions_sha256"] == sha(encode(selected))
        and final["independent_games"] == len(ROLES) * len(seeds),
        "Independent replay digest mismatch",
    )
    contrasts = {}
    for base, treatment in (("control", "capped"), ("initial", "control"), ("initial", "capped")):
        deltas = {
            key: paired_delta(values, metrics[treatment][key], indices)
            for key, values in metrics[base].items()
        }
        contrasts[f"{treatment}_minus_{base}"] = {
            **deltas,
            "relative_improvement": deltas["score"]["mean_difference"]
            / mean(metrics[base]["score"]),
        }
    return {
        "schema_version": 1,
        "champions": stages,
        "comparison": contrasts,
        "per_seed": per_seed,
        "seed_order": list(map(str, seeds)),
        "independent_sha256": digest.hexdigest(),
    }, initial


def diagnose(root, control, local, growth, audited, probes):
    first_divergence = {"population": None, "rng": None}
    limits = Counter()
    founder_history = {}
    previous = {}
    for g, row in enumerate(growth["generations"]):
        state = pair(root / "populations", g, 0)
        reference = pair(control / "populations", g, 0)
        for key, field in (("population", "population"), ("rng", "rng")):
            if first_divergence[key] is None and state[field] != reference[field]:
                first_divergence[key] = g
        metadata = (
            audited.transitions[g]
            if g
            else audited.at_generation(0, [p["id"] for p in state["population"]])
        )
        require(metadata == state["founder_cap"], "Founder metadata differs from replay")
        profiles = [action_profile(Individual.restore(p), probes) for p in state["population"]]
        founders = metadata["founder_by_individual"]
        counts = Counter(founders.values())
        for founder, count in counts.items():
            record = founder_history.setdefault(
                founder, {"first_generation": g, "last_generation": g, "peak_members": count}
            )
            record["last_generation"] = g
            record["peak_members"] = max(record["peak_members"], count)
        made = Counter(
            previous[p["parent_id"]] for p in state["population"] if p["operation"] == "mutation"
        )
        require(
            made == metadata["mutation_children_by_founder"]
            and sum(made.values()) == (29 if g else 0)
            and max(made.values(), default=0) <= FOUNDER_CAP
            and max(counts.values()) <= FOUNDER_CAP + 1,
            "Capped reproduction violates the registered quota",
        )
        limits["transitions_with_founder_at_cap"] += max(made.values(), default=0) == FOUNDER_CAP
        limits["restricted_tournaments"] += metadata["restricted_tournaments"]
        limits["short_tournaments"] += metadata["short_tournaments"]
        limits["mutation_children"] += sum(made.values())
        limits["max_mutation_children_from_one_founder"] = max(
            limits["max_mutation_children_from_one_founder"], max(made.values(), default=0)
        )
        limits["max_founder_size"] = max(limits["max_founder_size"], max(counts.values()))
        row["diversity"]["fixed_board_action_disagreement"] = disagreement(profiles)
        row["diversity"]["fixed_boards"] = len(probes)
        row["founders"] = {**metadata, "founder_sizes": dict(counts)}
        previous = founders
    for slot in range(local["population_size"] * len(local["generation_seeds"][0])):
        a, b = (pair(game_folder(p, 0), 0, slot)["game"] for p in (control, root))
        require(a == b, "Initial paired training replay differs")
    growth["founder_history"] = founder_history
    growth["first_divergence"] = first_divergence
    growth["cap_audit"] = dict(limits)


def matched_trajectories(before, after):
    result = []
    control_founders = {}
    control_children = {}
    for person in before["ancestry"]:
        parent = person["parent_id"]
        founder = control_founders[parent] if parent else person["id"]
        control_founders[person["id"]] = founder
        if person["operation"] == "mutation":
            control_children.setdefault(person["generation"], Counter())[founder] += 1
    for a, b in zip(before["generations"], after["generations"], strict=True):
        series = {"generation": b["generation"]}
        for role, row in (("control", a), ("capped", b)):
            d = row["diversity"]
            series[role] = {
                "mean_score": row["mean_score"],
                "best_score": row["best_score"],
                "max_tile": row["max_tile"],
                "mean_l2": d["mean_l2_distance"],
                "action_disagreement": d["fixed_board_action_disagreement"],
                "max_founder_share": d["max_founder_share"],
                "founder_count": len(d["founder_descendants"]),
                "unique_weights": d["unique_genome_hashes"],
                "founder_sizes": d["founder_descendants"],
                "mutation_children_by_founder": (
                    control_children.get(row["generation"], {})
                    if role == "control"
                    else row["founders"]["mutation_children_by_founder"]
                ),
            }
        series["capped"]["founder_by_individual"] = b["founders"]["founder_by_individual"]
        result.append(series)
    return result


def main():
    plan = load_plan()
    control = load_control()
    final = pair(ROOT / "study-final", 0, 0)
    frozen = pair(ROOT / "all-champions", 0, 0)
    require(final is not None and frozen is not None, "Study incomplete")
    probes, corrections = read_probes()
    require(len(probes) == 17 and len(corrections) == 6, "Control diagnostic definition differs")
    seeds = plan["independent_seeds"]
    indices = new_rng(plan["bootstrap_seed"]).integers(
        0, len(seeds), size=(plan["bootstrap_replicates"], len(seeds))
    )
    rows, matched_board = [], None
    for tag in RUN_IDS:
        local = intervention_plan(plan, control, tag)
        root, prior = RUNS / tag, CONTROL_RUNS / local["control_id"]
        checkpoint = pair(root / "study-final", 0, 0)
        require(
            matched_initial(root, prior)
            and final["lineages"][tag] == checkpoint
            and frozen["champions_sha256"][tag] == checkpoint["champions_sha256"],
            "Matched checkpoints differ",
        )
        print(f"Verifying {tag}", flush=True)
        audit = AuditSelection()
        with patch.object(phase75_analyze, "next_population", audit):
            growth = phase75_analyze.training(root, local)
        require(checkpoint["training_sha256"] == growth["training_sha256"], "Training digest")
        tested, board = independent(root, prior, local, indices)
        if matched_board is None:
            matched_board = board
        else:
            require(matched_board == board, "Across-lineage matched seed start failed")
        diagnose(root, prior, local, growth, audit, probes)
        old = json.loads((PRIOR_RESULTS / local["control_id"] / "growth.json").read_bytes())
        paired = matched_trajectories(old, growth)
        records = {
            role: {k: v[-1] for k, v in doc["score_and_tile_records"].items()}
            for role, doc in (("control", old), ("capped", growth))
        }
        final_stats = paired[-1]
        rows.append(
            {
                "run_id": tag,
                "control_id": local["control_id"],
                **tested["comparison"]["capped_minus_control"],
                "means": {r["role"]: r["mean_score"] for r in tested["champions"]},
                "training_games": sum(g["games"] for g in growth["generations"]),
                "transitions": growth["transitions_verified"],
                "independent_games": sum(r["games"] for r in tested["champions"]),
                "training_steps": sum(g["steps"] for g in growth["generations"]),
                "independent_steps": sum(r["steps"] for r in tested["champions"]),
                "training_records": records,
                "final_diversity": final_stats,
                "action_difference": (
                    final_stats["capped"]["action_disagreement"]
                    - final_stats["control"]["action_disagreement"]
                ),
                "cap_audit": growth["cap_audit"],
                "first_divergence": growth["first_divergence"],
            }
        )
        out = ARTIFACTS / tag
        out.mkdir(exist_ok=True)
        write_json(out / "growth.json", growth)
        write_json(out / "independent.json", tested)
        write_json(out / "trajectories.json", paired)
        write_json(
            out / "archive-performance.json",
            phase75_analyze.archive_performance(root, local, growth),
        )
    write_json(
        ARTIFACTS / "comparison.json",
        {
            "schema_version": 1,
            "lineages": rows,
            "summary": compare_summary(rows),
            "shared_seed_initial_boards_verified": len(matched_board),
            "fixed_probe_count": len(probes),
        },
    )


if __name__ == "__main__":
    main()
