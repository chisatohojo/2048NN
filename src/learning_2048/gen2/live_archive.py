"""Read committed live runs a generation or game at a time."""

import hashlib
import json
import re

from .replay import decode_game, require, version


def pair(root, index, sequence):
    stem = f"{index:05d}-{sequence:05d}"
    data, commit = root / f"{stem}.data", root / f"{stem}.commit"
    if not data.exists() and not commit.exists():
        return None
    require(data.is_file() and commit.is_file(), f"Unpaired checkpoint: {root.name}/{stem}")
    raw = data.read_bytes()
    ref = json.loads(commit.read_bytes())
    value = json.loads(raw)
    require(
        ref["data"] == data.name
        and ref["sha256"] == hashlib.sha256(raw).hexdigest()
        and ref["index"] == index
        and ref["sequence"] == sequence
        and ref["id"] == value["id"],
        f"Checkpoint hash or ID mismatch: {root.name}/{stem}",
    )
    return value


def layout(root, name):
    folder = root / name
    data = {p.stem for p in folder.glob("*.data")}
    refs = {p.stem for p in folder.glob("*.commit")}
    require(data == refs, f"Unpaired checkpoint in {name}; preserve files and inspect")
    entries = []
    for stem in sorted(data):
        require(re.fullmatch(r"\d{5}-\d{5}", stem) is not None, "Invalid checkpoint name")
        entries.append(tuple(map(int, stem.split("-"))))
    return entries


def metadata(report, population_size, seeds):
    values = {
        key: report[key]
        for key in (
            "games",
            "mean_score",
            "best_score",
            "historical_best",
            "max_tile",
            "representative_game_id",
        )
    }
    values["mean_fitness"] = sum(x["fitness"] for x in report["assessments"]) / population_size
    return {
        "generation": report["generation"],
        "population_size": population_size,
        "seeds": list(map(str, seeds)),
        "report": values,
    }


class LiveArchive:
    def __init__(self, root, plan):
        self.root = root
        self.plan = plan

    def catalog(self, completed):
        generation_list = []
        for g in range(completed):
            result = pair(self.root / "results", g, 0)
            version(result)
            generation_list.append(
                metadata(
                    result["report"], self.plan["population_size"], self.plan["generation_seeds"][g]
                )
            )
        return {"schema_version": 1, "partial": True, "generations": generation_list}

    def generation(self, g, completed):
        if not 0 <= g < completed:
            raise KeyError("Generation has not committed")
        population = pair(self.root / "populations", g, 0)
        result = pair(self.root / "results", g, 0)
        version(population)
        version(result)
        report = result["report"]
        seeds = self.plan["generation_seeds"][g]
        gen = metadata(report, len(population["population"]), seeds)
        stats = {x["individual_id"]: x for x in report["assessments"]}
        people = []
        for index, record in enumerate(population["population"]):
            ident = record["id"]
            info = {
                key: record[key]
                for key in (
                    "id",
                    "generation",
                    "parent_id",
                    "operation",
                    "sha256",
                    "changed_parameters",
                )
            }
            encoded = record["genome_b64"]
            import base64

            require(
                hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()
                == info["sha256"],
                "Archive genome hash mismatch",
            )
            games = []
            for i, seed in enumerate(seeds):
                row = pair(self.root / "games", g, index * len(seeds) + i)
                game = row["game"]
                version(game)
                require(
                    game["individual_id"] == ident
                    and game["seed"] == seed
                    and row["genome_sha256"] == info["sha256"],
                    "Archive game owner mismatch",
                )
                games.append(
                    {
                        "id": row["id"],
                        "seed": str(seed),
                        **{
                            key: game[key]
                            for key in ("score", "max_tile", "step_count", "end_reason")
                        },
                    }
                )
            people.append({**info, "games": games, "stats": stats[ident]})
        gen["individuals"] = people
        return gen

    def game(self, ident, completed):
        match = re.fullmatch(r"g(\d{3})-game(\d{5})", ident)
        if not match:
            raise KeyError("Unknown game ID")
        g, slot = map(int, match.groups())
        if not 0 <= g < completed:
            raise KeyError("Generation has not committed")
        limit = self.plan["population_size"] * len(self.plan["generation_seeds"][g])
        if not 0 <= slot < limit:
            raise KeyError("Unknown game slot")
        row = pair(self.root / "games", g, slot)
        require(row is not None and row["id"] == ident, "Archive game register mismatch")
        game = row["game"]
        return {
            "schema_version": 1,
            "id": ident,
            "seed": str(game["seed"]),
            "end_reason": game["end_reason"],
            "frames": decode_game(game, self.plan["step_cap"]),
        }
