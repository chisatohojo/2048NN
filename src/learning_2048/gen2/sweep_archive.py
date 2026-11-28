"""Generation-sharded game records with an independently rebuildable replay index."""

import re
from collections import OrderedDict
from threading import Lock

from .live_archive import metadata, pair
from .replay import decode_game, require, version


def game_folder(root, generation):
    return root / "games" / f"{generation:05d}"


def generation_index(state, result, ordered_games, seeds):
    population = state["population"]
    gen = metadata(result["report"], len(population), seeds)
    stats = {entry["individual_id"]: entry for entry in result["report"]["assessments"]}
    people = []
    for i, person in enumerate(population):
        ident = person["id"]
        info = {
            key: person[key]
            for key in (
                "id",
                "generation",
                "parent_id",
                "operation",
                "sha256",
                "changed_parameters",
            )
        }
        info["stats"] = stats[ident]
        info["games"] = []
        for j, seed in enumerate(seeds):
            row = ordered_games[i * len(seeds) + j]
            game = row["game"]
            require(
                game["individual_id"] == ident
                and game["seed"] == seed
                and row["genome_sha256"] == person["sha256"],
                "Index source game mismatch",
            )
            info["games"].append(
                {
                    "id": row["id"],
                    "seed": str(seed),
                    **{k: game[k] for k in ("score", "max_tile", "step_count", "end_reason")},
                }
            )
        people.append(info)
    return {
        "schema_version": 1,
        "id": f"index-{gen['generation']}",
        "summary": gen,
        "individuals": people,
    }


class SweepArchive:
    def __init__(self, root, plan):
        self.root, self.plan = root, plan
        self.cache = OrderedDict()
        self.lock = Lock()

    def rebuild(self, g):
        state = pair(self.root / "populations", g, 0)
        result = pair(self.root / "results", g, 0)
        version(state)
        version(result)
        seeds = self.plan["generation_seeds"][g]
        games = [
            pair(game_folder(self.root, g), g, slot)
            for slot in range(self.plan["population_size"] * len(seeds))
        ]
        return generation_index(state, result, games, seeds)

    def index(self, g):
        directory = self.root / "index"
        try:
            data = directory / f"{g:05d}-00000.data"
            commit = directory / f"{g:05d}-00000.commit"
            stamp = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (data, commit))
            with self.lock:
                found = self.cache.get(g)
                if found and found[0] == stamp:
                    self.cache.move_to_end(g)
                    return found[1]
            entry = pair(directory, g, 0)
            version(entry)
            require(entry["summary"]["generation"] == g, "Wrong index generation")
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            return self.rebuild(g)
        with self.lock:
            self.cache[g] = (stamp, entry)
            self.cache.move_to_end(g)
            while len(self.cache) > 3:
                self.cache.popitem(last=False)
        return entry

    def catalog(self, completed, offset=0, limit=None):
        stop = completed if limit is None else min(completed, offset + limit)
        return {
            "schema_version": 1,
            "partial": True,
            "total": completed,
            "generations": [self.index(g)["summary"] for g in range(offset, stop)],
        }

    def generation(self, g, completed):
        if not 0 <= g < completed:
            raise KeyError("Generation has not committed")
        record = self.index(g)
        return {**record["summary"], "individuals": record["individuals"]}

    def game(self, ident, completed):
        match = re.fullmatch(r"g(\d{3,5})-game(\d{5})", ident)
        if match is None:
            raise KeyError("Invalid game ID")
        g, slot = map(int, match.groups())
        if not 0 <= g < completed:
            raise KeyError("Generation has not committed")
        seeds = self.plan["generation_seeds"][g]
        if not 0 <= slot < self.plan["population_size"] * len(seeds):
            raise KeyError("Invalid game slot")
        row = pair(game_folder(self.root, g), g, slot)
        require(row is not None and row["id"] == ident, "Game ID mismatch")
        game = row["game"]
        return {
            "schema_version": 1,
            "id": ident,
            "seed": str(game["seed"]),
            "end_reason": game["end_reason"],
            "frames": decode_game(game, self.plan["step_cap"]),
        }
