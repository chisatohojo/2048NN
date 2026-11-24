"""Independently check exported trajectory physics and observation provenance."""

import gzip
import hashlib
import io
import json
import zipfile

import numpy as np

from learning_2048.rules import move
from scripts.phase620_features import INDEX
from scripts.phase620_guard import ROOT, RUN, digest, write_json


def main():
    lock = json.loads((ROOT / "implementation-lock.json").read_text())
    for name, expected in lock.items():
        if digest(__import__("pathlib").Path(name)) != expected:
            raise ValueError(f"Analysis implementation changed: {name}")
    total_games = total_boards = sampled_rules = observations = 0
    for phase in ("618", "616r", "614"):
        games = [
            json.loads(s) for s in (ROOT / f"phase{phase}-games.jsonl").read_text().splitlines()
        ]
        by_id = {g["id"]: g for g in games}
        if len(by_id) != len(games):
            raise ValueError("Duplicate exported game")
        with zipfile.ZipFile(RUN / f"phase{phase}-trajectories.zip") as archive:
            if len(archive.namelist()) != len(games):
                raise ValueError("Archive denominator differs")
            for game in games:
                with np.load(io.BytesIO(archive.read(game["archive_key"]))) as saved:
                    b, s, f, actions = (
                        saved[k] for k in ("boards", "scores", "features", "actions")
                    )
                    mass = np.where(b == 0, 0, 2 ** b.astype(np.int64)).sum(axis=1)
                    if not np.isin(np.diff(mass), [2, 4]).all():
                        raise ValueError("Tile mass conservation differs from single spawn")
                    if not np.array_equal(
                        np.diff(s), saved["action_features"][np.arange(len(actions)), actions, 3]
                    ):
                        raise ValueError("Score differences differ from merge scores")
                    if not np.array_equal(
                        np.diff(f[:, INDEX["empty"]]), f[:-1, INDEX["selected_delta_after_spawn"]]
                    ):
                        raise ValueError("Observed empty changes differ from selected move")
                    for step in sorted({0, len(actions) // 2, len(actions)}):
                        tiles = tuple(0 if r == 0 else 1 << int(r) for r in b[step])
                        for action in range(4):
                            after, score, legal = move(tiles, action)
                            stored = saved["action_features"][step, action]
                            if legal:
                                delta = after.count(0) - tiles.count(0)
                                if stored.tolist() != [delta, delta - 1, delta, score]:
                                    raise ValueError("Independent literal move differs")
                            elif not np.isnan(stored).all():
                                raise ValueError("Illegal action exported as valid")
                            sampled_rules += 1
                    total_boards += len(b)
                    total_games += 1
            with gzip.open(
                ROOT / f"phase{phase}-observations.jsonl.gz", "rt", encoding="utf-8"
            ) as h:
                last_key, saved = None, None
                try:
                    for raw in h:
                        row = json.loads(raw)
                        if not row["available"]:
                            if "features" in row:
                                raise ValueError("Missing observation imputed")
                            continue
                        key = by_id[row["id"]]["archive_key"]
                        if key != last_key:
                            if saved is not None:
                                saved.close()
                            saved = np.load(io.BytesIO(archive.read(key)))
                            last_key = key
                        step = row["relative_step"]
                        tiles = [0 if r == 0 else 1 << int(r) for r in saved["boards"][step]]
                        if row["board_tiles"] != tiles or row["score"] != int(
                            saved["scores"][step]
                        ):
                            raise ValueError("Observation provenance mismatch")
                        observations += 1
                finally:
                    if saved is not None:
                        saved.close()
    write_json(
        ROOT / "export-audit.json",
        {
            "games": total_games,
            "boards": total_boards,
            "independent_literal_action_checks": sampled_rules,
            "available_observations": observations,
            "all_checks_passed": True,
            "implementation_lock_verified": True,
            "schema_sha256": hashlib.sha256((ROOT / "schema.json").read_bytes()).hexdigest(),
        },
    )
    print(f"export audit games={total_games} boards={total_boards} observations={observations}")


if __name__ == "__main__":
    main()
