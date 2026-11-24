"""Read-only Phase 7.1 replay, driven solely by recorded actions and tile spawns."""

import base64
import hashlib
import json
import math
from statistics import mean

from learning_2048.rules import move, moves_available

VERSION = 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def version(record):
    require(record["schema_version"] == VERSION, "Unknown replay schema")


def decode_game(game, cap):
    version(game)
    for key, kind in (("start", "game_start"), ("finish", "game_end")):
        version(game[key])
        require(game[key]["type"] == kind, "Invalid game boundary")
    board = tuple(game["start"]["board"])
    require(
        len(board) == 16
        and all(type(tile) is int and tile in (0, 2, 4) for tile in board)
        and sum(bool(tile) for tile in board) == 2,
        "Invalid initial board",
    )
    stream = base64.b64decode(game["moves_b64"], validate=True)
    require(1 <= len(stream) == game["step_count"] <= cap, "Invalid move count")
    score = 0
    maximum = max(board)
    frames = [{"board": list(board), "score": score, "max_tile": maximum}]
    milestones = []
    for step, packed in enumerate(stream, 1):
        action, cell = packed & 3, (packed >> 2) & 15
        tile = 4 if packed & 64 else 2
        afterstate, delta, valid = move(board, action)
        require(packed < 128 and valid and afterstate[cell] == 0, f"Invalid move {step}")
        board = (*afterstate[:cell], tile, *afterstate[cell + 1 :])
        score += delta
        if max(board) > maximum:
            maximum = max(board)
            milestones.append(
                {"schema_version": VERSION, "type": "tile_reached", "step": step, "tile": maximum}
            )
        frames.append(
            {
                "board": list(board),
                "score": score,
                "max_tile": maximum,
                "action": action,
                "spawn_cell": cell,
                "spawn_tile": tile,
            }
        )
    ended = not moves_available(board)
    require(
        (ended or len(stream) == cap)
        and game["end_reason"] == ("natural_game_over" if ended else "step_cap")
        and list(board) == game["finish"]["board"]
        and score == game["score"]
        and maximum == game["max_tile"]
        and milestones == game["milestones"],
        "Final board, score, milestones or termination mismatch",
    )
    return frames


def records(directory):
    """Validate Phase 6.13R data/commit pairs without opening a writer."""
    require(directory.is_dir(), f"Missing archive directory: {directory.name}")
    data = {p.stem: p for p in directory.glob("*.data")}
    refs = {p.stem: p for p in directory.glob("*.commit")}
    require(set(data) == set(refs) and bool(data), "Missing data/commit pair")
    for stem in sorted(refs):
        ref = json.loads(refs[stem].read_bytes())
        raw = data[stem].read_bytes()
        require(
            ref["data"] == data[stem].name
            and hashlib.sha256(raw).hexdigest() == ref["sha256"]
            and stem == f"{ref['index']:05d}-{ref['sequence']:05d}",
            f"Record hash or sequence mismatch: {stem}",
        )
        state = json.loads(raw)
        require(state["id"] == ref["id"], f"Record identity mismatch: {stem}")
        yield ref, state


class ReplayArchive:
    def __init__(self, root):
        self.games = {}
        self.generations = []
        individuals = {}
        plans = None
        for ref, state in records(root / "populations"):
            version(state)
            number = len(self.generations)
            require(ref["index"] == state["generation"] == number, "Population sequence mismatch")
            if plans is None:
                plans = state["plan"]
            require(state["plan"] == plans, "Inconsistent run plan")
            events = state["events"]
            for event in events:
                version(event)
            transitions = [event for event in events if event["type"] == "generation_transition"]
            require(
                [event["generation"] for event in transitions] == ([number] if number else []),
                "Missing generation transition",
            )
            created = {
                event["individual_id"]: event
                for event in events
                if event["type"] == "individual_created"
            }
            group = {}
            for item in state["population"]:
                ident = item["id"]
                raw = base64.b64decode(item["genome_b64"], validate=True)
                require(
                    item["generation"] == number
                    and ident not in individuals
                    and len(raw) == 82832
                    and hashlib.sha256(raw).hexdigest() == item["sha256"],
                    "Invalid genome record",
                )
                parent = item["parent_id"]
                entry = created[ident]
                require(
                    entry["genome_sha256"] == item["sha256"]
                    and all(entry[k] == item[k] for k in ("generation", "parent_id", "operation")),
                    "Creation event disagrees with individual",
                )
                require(
                    parent is None
                    or (parent in individuals and individuals[parent]["generation"] == number - 1),
                    "Invalid parent reference",
                )
                info = {
                    key: item[key]
                    for key in (
                        "id",
                        "generation",
                        "parent_id",
                        "operation",
                        "sha256",
                        "changed_parameters",
                    )
                }
                info["games"] = []
                group[ident] = individuals[ident] = info
            require(len(group) == plans["population_size"], "Incomplete population")
            self.generations.append(
                {
                    "generation": number,
                    "individuals": list(group.values()),
                    "seeds": list(map(str, plans["generation_seeds"][number])),
                }
            )
        require(len(self.generations) == len(plans["generation_seeds"]), "Missing generations")
        self.cap = plans["step_cap"]
        for ref, row in records(root / "games"):
            item = row["game"]
            version(item)
            number, slot = ref["index"], ref["sequence"]
            gen = self.generations[number]
            index, seed_index = divmod(slot, len(gen["seeds"]))
            info = gen["individuals"][index]
            game_id = row["id"]
            require(
                item["generation"] == number
                and item["individual_id"] == info["id"]
                and row["genome_sha256"] == info["sha256"]
                and game_id not in self.games
                and str(item["seed"]) == gen["seeds"][seed_index]
                and len(info["games"]) == seed_index,
                "Game identity, seed or genome mismatch",
            )
            game_meta = {
                key: item[key] for key in ("score", "max_tile", "step_count", "end_reason")
            }
            info["games"].append({"id": game_id, "seed": str(item["seed"]), **game_meta})
            self.games[game_id] = item
        self.representatives = {}
        count = 0
        for ref, result in records(root / "results"):
            version(result)
            gen = self.generations[count]
            report = result["report"]
            require(count == ref["index"] == report["generation"], "Result sequence mismatch")
            assessments = {entry["individual_id"]: entry for entry in report["assessments"]}
            require(len(assessments) == len(gen["individuals"]), "Missing assessments")
            for info in gen["individuals"]:
                games = info["games"]
                stats = assessments[info["id"]]
                require(len(games) == stats["game_count"] == len(gen["seeds"]), "Missing games")
                scores = [game["score"] for game in games]
                require(
                    stats["mean_score"] == mean(scores)
                    and stats["best_score"] == max(scores)
                    and stats["max_tile"] == max(game["max_tile"] for game in games)
                    and stats["fitness"] == math.fsum(map(math.log1p, scores)) / len(scores),
                    "Individual statistics mismatch",
                )
                info["stats"] = stats
            gen["report"] = {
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
            gen["report"]["mean_fitness"] = mean(
                item["stats"]["fitness"] for item in gen["individuals"]
            )
            rep = result["representative"]
            require(rep["game_id"] == report["representative_game_id"], "Representative mismatch")
            cohort = [game for p in gen["individuals"] for game in p["games"]]
            best = max(cohort, key=lambda item: item["score"])
            previous = self.generations[count - 1]["report"]["historical_best"] if count else 0
            require(
                report["games"] == len(cohort)
                and report["mean_score"] == mean(item["score"] for item in cohort)
                and report["max_tile"] == max(item["max_tile"] for item in cohort)
                and report["best_score"] == best["score"]
                and report["historical_best"] == max(previous, best["score"])
                and rep["game_id"] == best["id"],
                "Generation statistics mismatch",
            )
            self.representatives[rep["game_id"]] = rep["frames"]
            count += 1
        require(count == len(self.generations), "Missing results")

    def replay(self, game_id):
        game = self.games[game_id]
        return {
            "schema_version": VERSION,
            "id": game_id,
            "seed": str(game["seed"]),
            "end_reason": game["end_reason"],
            "frames": decode_game(game, self.cap),
        }

    def audit(self):
        steps = 0
        for game_id in self.games:
            frames = self.replay(game_id)["frames"]
            steps += len(frames) - 1
            if game_id in self.representatives:
                old = self.representatives[game_id]
                require(len(old) == len(frames) - 1, "Representative length mismatch")
                for step, (original, frame) in enumerate(zip(old, frames[1:], strict=True), 1):
                    version(original)
                    require(
                        original["step"] == step
                        and original["type"] == "board_move"
                        and all(original[k] == v for k, v in frame.items() if k != "max_tile"),
                        "Representative frame mismatch",
                    )
        return {
            "games": len(self.games),
            "steps": steps,
            "generations": len(self.generations),
            "representatives": len(self.representatives),
        }
