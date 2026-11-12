"""Reproduce the Phase 6.2 pre-training diagnostic without changing its logs."""

import itertools
import json
from collections import Counter
from pathlib import Path


def main():
    selection = json.loads(
        Path("runs/phase62-collection/selected.json").read_text(encoding="utf-8")
    )
    states = [
        json.loads(Path(item["path"]).read_text(encoding="utf-8"))
        for records in selection["selected"].values()
        for item in records
    ]
    boards = [tuple(state["board"]) for state in states]
    distances = [
        sum(a != b for a, b in zip(x, y, strict=True)) for x, y in itertools.combinations(boards, 2)
    ]
    rng_states = [json.dumps(state["environment_rng_state"], sort_keys=True) for state in states]
    groups = {}
    with Path("runs/phase62-main/training.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            group = groups.setdefault(
                row["condition"],
                {"games": 0, "steps": 0, "td_updates": 0, "max_tiles": {},
                 "board_visits": [0, 0, 0], "tuple_updates": [0, 0, 0], "state_selection": {}},
            )
            group["games"] += 1
            group["steps"] += row["steps"]
            group["td_updates"] += row["updates"]
            tile = str(row["max_tile"])
            group["max_tiles"][tile] = group["max_tiles"].get(tile, 0) + 1
            for j in range(3):
                group["board_visits"][j] += row["board_visits"][j]
                group["tuple_updates"][j] += row["tuple_effective_updates"][j]
            if row["state_seed"] is not None:
                seed = str(row["state_seed"])
                group["state_selection"][seed] = group["state_selection"].get(seed, 0) + 1
    for group in groups.values():
        group["mean_game_steps"] = group["steps"] / group["games"]
        group["distinct_states_reused"] = len(group["state_selection"])
        group["max_reuses"] = max(group["state_selection"].values(), default=0)
        del group["state_selection"]
    result = {
        "source": "saved phase62 logs; before phase63 learning", "groups": groups,
        "selected_states": len(states), "exact_unique_boards": len(set(boards)),
        "unique_saved_environment_rng_states": len(set(rng_states)),
        "pairwise_hamming_distance_counts": dict(sorted(Counter(distances).items())),
        "empty_cell_counts": dict(sorted(Counter(x["empty_cells"] for x in states).items())),
        "count4096": dict(Counter(x["count4096"] for x in states)),
        "limitations": [
            "Phase 6.2 logs do not record 2048-specific per-step visits or exact lower tile "
            "feature update distribution; end-of-episode max tile does not establish per-step "
            "frequency.",
            "Same saved state restores the identical environment and tie RNG states; state reuse "
            "repeats the same random stream until policy divergence.",
            "Hamming distance compares aligned boards and is not a semantic or symmetry-invariant "
            "diversity measure.",
        ],
    }
    # JSON keys may be integers in memory and strings in the saved file.
    normalized = json.loads(json.dumps(result))
    output = Path("artifacts/phase63/phase62-diagnosis.json")
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != normalized:
            raise ValueError("Existing diagnosis differs")
        print("Existing diagnosis verified")
    else:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
