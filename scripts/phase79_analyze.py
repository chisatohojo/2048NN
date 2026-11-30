"""Verify new replays and measure 900 generations of the retained lineage."""

from collections import Counter
from statistics import mean, median

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.sweep_archive import game_folder
from scripts.phase70_support import write_json
from scripts.phase76_analyze import read_probes
from scripts.phase78_analyze import extend_summary, independent, verify_partial
from scripts.phase79_guard import ARTIFACTS
from scripts.phase79_run import (
    GENERATIONS,
    PARENT,
    RUN,
    archive_for,
    champions,
    historic_growth,
    load_plan,
    parent_checkpoint,
)
from scripts.phase79_train import FIRST, LAST

TILES = (256, 512, 1024, 2048)
PRIMARY = (499, 899)
EXPLORATORY = (
    (0, 99),
    (99, 499),
    (0, 899),
    (399, 899),
    (799, 899),
    (499, 599),
    (499, 699),
    (499, 799),
)


def founder_map(ancestry):
    roots = {}
    for row in ancestry:
        parent = row["parent_id"]
        roots[row["id"]] = roots[parent] if parent else f"founder:{row['id']}"
    return roots


def high_tile_record(row, founders, role, run_id, cap):
    game = row["game"]
    frames = decode_game(game, cap)
    reached = {
        str(m["tile"]): {
            "step": m["step"],
            "before": frames[max(0, m["step"] - 1)],
            "after": frames[m["step"]],
        }
        for m in game["milestones"]
        if m["tile"] >= 1024
    }
    require("1024" in reached, "Missing first 1024 milestone")
    return {
        "seed_role": role,
        "run_id": run_id,
        "generation": game["generation"],
        "individual_id": game["individual_id"],
        "evaluation_game_id": row["id"],
        "founder_id": founders[game["individual_id"]],
        "score": game["score"],
        "max_tile": game["max_tile"],
        "reached": reached,
        "remaining_steps_after_1024": game["step_count"] - reached["1024"]["step"],
        "remaining_score_after_1024": game["score"] - reached["1024"]["after"]["score"],
        "end_reason": game["end_reason"],
        "final": frames[-1],
    }


def terminal_summary(records):
    misses = [row for row in records if row["max_tile"] < 2048]
    moves = [row["remaining_steps_after_1024"] for row in misses]
    return {
        "reached_1024": len(records),
        "reached_2048": len(records) - len(misses),
        "finished_below_2048_by_reason": dict(Counter(row["end_reason"] for row in misses)),
        "moves_after_1024_in_games_finishing_below_2048": {
            "min": min(moves) if moves else None,
            "median": median(moves) if moves else None,
            "mean": mean(moves) if moves else None,
            "max": max(moves) if moves else None,
        },
    }


def diagnose(plan, growth, evaluation):
    founders = founder_map(growth["ancestry"])
    selection_high = []
    for item in growth["high_tile_games"]:
        g, slot = map(int, item["id"][1:].split("-game"))
        source = archive_for(g)
        row = pair(game_folder(source, g), g, slot)
        require(row["id"] == item["id"], "High-tile replay identity differs")
        result = high_tile_record(row, founders, "selection", source.name, plan["step_cap"])
        selection_high.append(result)
        item.update(
            founder_id=result["founder_id"],
            run_id=source.name,
            first_1024_step=result["reached"]["1024"]["step"],
        )

    evaluation_high = []
    if evaluation is not None:
        for g in GENERATIONS:
            for slot, tile_reached in enumerate(evaluation["per_seed"][g]["reach_1024"]):
                if tile_reached:
                    row = pair(RUN / "independent" / f"{g:05d}", g, slot)
                    record = high_tile_record(
                        row, founders, "independent", RUN.name, plan["step_cap"]
                    )
                    evaluation_high.append({**record, "shared_seed_slot": slot})

    blocks = []
    rows = growth["generations"]
    for start in range(0, len(rows), 100):
        cohort = rows[start : start + 100]
        games = sum(row["games"] for row in cohort)
        reach = [{int(tile): n for tile, n in row["reached"].items()} for row in cohort]
        high = {str(t): sum(counts[t] for counts in reach) for t in (1024, 2048)}
        blocks.append(
            {
                "first_generation": start,
                "last_generation": cohort[-1]["generation"],
                "games": games,
                "mean_score": sum(row["mean_score"] * row["games"] for row in cohort) / games,
                "mean_steps": sum(row["steps"] for row in cohort) / games,
                "games_at_least": high,
                "rate_at_least": {t: n / games for t, n in high.items()},
                "elites_updated": sum(
                    bool((row.get("elite") or {}).get("weight_changed")) for row in cohort
                ),
            }
        )
    require(
        len(selection_high) == sum(b["games_at_least"]["1024"] for b in blocks),
        "At least one recorded 1024 game is missing",
    )
    return {
        "schema_version": 1,
        "blocks": blocks,
        "selection_after_1024": terminal_summary(selection_high),
        "independent_after_1024": terminal_summary(evaluation_high) if evaluation else None,
        "selection_games": selection_high,
        "independent_games": evaluation_high,
    }


def main():
    plan = load_plan()
    parent = parent_checkpoint(plan)
    probes, _ = read_probes()
    growth = extend_summary(
        plan, parent, historic_growth(), probes, root=RUN, parent_id=PARENT.name, first=FIRST
    )
    final = pair(RUN / "study-final", 0, 0)
    evaluation = None
    if final is not None:
        require(
            growth["last_verified_generation"] == LAST
            and final["training_sha256"] == growth["training_sha256"]
            and sum(row["games"] for row in growth["generations"]) == 115200,
            "Study marker differs from the full training archive",
        )
        evaluation = independent(
            plan,
            final,
            root=RUN,
            select=champions,
            primary=PRIMARY,
            comparisons=EXPLORATORY,
            tiles=TILES,
        )
    else:
        partial = verify_partial(plan, growth, root=RUN, first=FIRST, last=LAST, select=champions)
        write_json(ARTIFACTS / "partial-progress.json", partial)
    high = diagnose(plan, growth, evaluation)
    if evaluation is not None:
        write_json(ARTIFACTS / "independent.json", evaluation)
    write_json(ARTIFACTS / "high-tile.json", high)
    write_json(ARTIFACTS / "growth.json", growth)


if __name__ == "__main__":
    main()
