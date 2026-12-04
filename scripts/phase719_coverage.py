"""Report fixed low/high/crowded search costs and exact encoder duplicate counts."""

import json
from pathlib import Path

import numpy as np

from learning_2048.afterstate import local_fast, local_value
from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.search import next_choices, spawn_tree
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase716_learning import local_search
from scripts.phase719_guard import ROOT
from scripts.phase719_profile import benchmark, configure, fixture


def main():
    configure()
    config = json.loads(Path("configs/phase719-plan.json").read_bytes())
    saved = fixture()
    arrays = local_value.unpack(unbinary(saved["state"]["online"]))
    strata = {}
    for category, data in saved["strata"].items():
        boards = np.array(data, np.int8)
        choices = [candidates(b) for b in boards]
        total = unique = 0
        for choice in choices:
            spawned, _, _ = spawn_tree(choice[0], choice[2])
            leaves, _, legal = next_choices(spawned)
            encoded = np.minimum(leaves[legal], 17)
            total += len(encoded)
            unique += len(np.unique(encoded, axis=0))
        rounds = []
        for round_id in range(config["profile_rounds"]):
            results = {}
            for name, search in (("old", local_search), ("optimized", local_fast.search))[
                :: 1 if round_id % 2 == 0 else -1
            ]:
                results[name] = {
                    str(depth): benchmark(
                        lambda search=search, depth=depth, choices=choices: [
                            search(c, arrays, depth) for c in choices
                        ],
                        config["profile_repeats"],
                    )
                    for depth in (1, 2)
                }
            rounds.append(results)
        strata[category] = {
            "boards": len(boards),
            "max_ranks": boards.max(axis=1).tolist(),
            "empty_cells": (boards == 0).sum(axis=1).tolist(),
            "rounds": rounds,
            "leaf_boards": total,
            "unique_encoded_leaf_boards": unique,
            "duplicate_fraction": 1 - unique / total if total else 0,
        }
    write_json(
        ROOT / "stratified-costs.json",
        {
            "input_sha256": saved["boards_sha256"],
            "strata": strata,
            "purpose": "coverage diagnostics; the preregistered primary ratio is unchanged",
            "phase715_reuse": {
                "encoder_compatible": True,
                "implemented": False,
                "reason": (
                    "changing GEMM batch shape needs separate bitwise and gradient validation; "
                    "two registered implementation candidates are complete"
                ),
                "cache_scope_if_used": "one call or fixed-weight TD batch only",
            },
        },
    )


if __name__ == "__main__":
    main()
