"""Serve the three generation shards as one read-only Evolution Arena."""

import argparse
import json

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import require
from learning_2048.gen2.sweep_archive import SweepArchive
from scripts.phase75_view import IndependentArchive
from scripts.phase78_view import CombinedArchive, archived_server
from scripts.phase79_guard import ARTIFACTS
from scripts.phase79_run import (
    FIRST_RUN,
    PARENT,
    RUN,
    RUN_ID,
    archive_for,
    load_plan,
    prior_checkpoint,
    prior_plan,
)
from scripts.phase79_train import LAST
from scripts.phase613r_store import encode, sha


class SegmentedArchive(CombinedArchive):
    def __init__(self, plans, generations):
        self.last = len(generations) - 1
        seeds = [batch for plan in plans for batch in plan["generation_seeds"]]
        self.archives = {
            root: SweepArchive(root, {**plan, "generation_seeds": seeds})
            for root, plan in zip((FIRST_RUN, PARENT, RUN), plans, strict=True)
        }
        self.summaries = []
        historical = 0
        for g, row in enumerate(generations):
            require(row["generation"] == g, "Replay catalog contains a generation gap")
            historical = max(historical, row["best_score"])
            report = {
                name: row[name]
                for name in ("games", "mean_score", "best_score", "mean_fitness", "max_tile")
            }
            self.summaries.append(
                {
                    "generation": g,
                    "population_size": 32,
                    "seeds": list(map(str, seeds[g])),
                    "report": {
                        **report,
                        "historical_best": historical,
                        "representative_game_id": row["representative_game"],
                    },
                }
            )

    def select(self, generation):
        if not 0 <= generation <= self.last:
            raise KeyError("Unknown generation")
        return self.archives[archive_for(generation)]


def study_server(plan, port):
    previous = prior_plan()
    first = prior_checkpoint(previous)[0]["plan"]
    growth = json.loads((ARTIFACTS / "growth.json").read_bytes())
    final = pair(RUN / "study-final", 0, 0)
    independent = None
    if final is not None:
        selection = pair(RUN / "champions", 0, 0)
        require(
            final["last_generation"] == growth["last_verified_generation"] == LAST
            and final["training_games"] == 51200
            and final["independent_games"] == 1600
            and final["champions_sha256"] == sha(encode(selection))
            and final["training_sha256"] == growth["training_sha256"],
            "Study archive differs from the registered run",
        )
        independent = IndependentArchive(RUN, plan, selection)
    archive = SegmentedArchive((first, previous, plan), growth["generations"])
    return archived_server(RUN, plan, archive, independent, growth, ARTIFACTS, "7.9", port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, choices=(RUN_ID,))
    parser.add_argument("--port", type=int, default=18763)
    args = parser.parse_args()
    with study_server(load_plan(), args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
