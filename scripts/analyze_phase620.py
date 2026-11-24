"""Read-only post-4096 diagnostics from immutable development histories."""

import gzip
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from scripts.experiment_phase613 import rng_state  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.phase620_features import NAMES, replay, trajectory_features  # noqa: E402
from scripts.phase620_guard import ROOT, RUN, digest, write_json  # noqa: E402

PHASES = (
    ("618", "runs/phase618-main/records", "seed_start", 997, 18),
    ("616r", "runs/phase616r-main/evaluation/records", "eval_seed_start", 982, 19),
    ("614", "runs/phase614-main/records", "seed_start", 973, 20),
)
LANDMARKS = (0, 100, 250, 500, 800, 1000)
BEFORE = (100, 50, 20, 10, 0)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def line(handle, value):
    handle.write(
        json.dumps(clean(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )


def records(root, phase):
    """One game's saved checkpoint chain at a time; Store checks every payload hash."""
    if not Path(root).is_dir():
        raise FileNotFoundError(root)
    group = []
    current = -1
    for ref, row in Store(root).iter_records():
        index = ref["index"]
        if index != current:
            if group:
                if not complete(group[-1], phase):
                    raise ValueError("Unfinished historical game")
                yield current, group
            if index != current + 1 or ref["sequence"] != 0:
                raise ValueError("Missing game or sequence")
            current, group = index, []
        if ref["sequence"] != len(group) or (group and complete(group[-1], phase)):
            raise ValueError("Out of order or duplicate checkpoint")
        group.append(row)
    if group:
        if not complete(group[-1], phase):
            raise ValueError("Incomplete last game")
        yield current, group


def complete(row, phase):
    return "_event" in row if phase == "614" else row.get("complete", phase == "616r")


def normalize(row, phase):
    return row["result"] if phase == "616r" else row


def check_saved(game, boards, scores, actions, start):
    n = len(game["actions"])
    if (
        game["start"] != start
        or n > len(actions)
        or game["actions"] != actions[:n]
        or game["board"] != boards[n].tolist()
        or game["score"] != int(scores[n])
        or game["ranks"] != boards[1 : n + 1].max(axis=1).tolist()
        or game["empty"] != (boards[1 : n + 1] == 0).sum(axis=1).tolist()
        or bool(game["paid"]) != bool(np.max(boards[: n + 1]) >= 11)
    ):
        raise ValueError("Saved board/score/rank/empty/action/paid checkpoint mismatch")
    _, _, legal = candidates(boards[n])
    if bool(game["over"]) != bool(not legal.any()):
        raise ValueError("Saved terminal reason mismatch")


def observation(meta, label, offset, boards, scores, features, actions):
    result = {
        **{k: v for k, v in meta.items() if k not in ("within_game_means", "example_candidates")},
        "observation": label,
        "relative_step": offset,
    }
    if offset < 0 or offset >= len(boards):
        result.update(available=False, missing_reason="before_4096" if offset < 0 else "after_end")
        return result
    b = boards[offset]
    result.update(
        available=True,
        step=meta["arrival_step"] + offset,
        score=int(scores[offset]),
        board_tiles=[0 if r == 0 else 1 << int(r) for r in b],
        max_tile=1 << int(b.max()),
        max_positions=np.flatnonzero(b == b.max()).tolist(),
        next_recorded_action=int(actions[offset]) if offset < len(actions) else None,
        features=dict(zip(NAMES, features[offset].tolist(), strict=True)),
        already_8192=meta["first8192_relative"] is not None
        and offset >= meta["first8192_relative"],
        remaining_to_natural_end=meta["post_moves"] - offset if meta["natural_end"] else None,
    )
    return clean(result)


def phase_analysis(phase, root, seed_key, expected_arrivals, expected_successes):
    started = time.monotonic()
    plan = json.loads(Path(f"configs/phase{phase}-plan.json").read_text())
    for path, expected in plan["source_sha256"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    models = (
        [m["stage1"] for m in plan["models"]]
        if phase == "618"
        else [plan["models"][str(i)] for i in range(5)]
    )
    weights, weight_hashes = [], []
    for model in models:
        if digest(Path(model["path"])) != model["sha256"]:
            raise ValueError("Frozen model hash mismatch")
        w, metadata = load_checkpoint(model["path"])
        w.flags.writeable = False
        weights.append(w)
        weight_hashes.append(metadata["weight_sha256"])
    games, observations, identities = [], [], []
    checkpoint_count = prefix_moves = post_boards = successes = 0
    archive_path = RUN / f"phase{phase}-trajectories.zip"
    with (
        (ROOT / f"phase{phase}-games.jsonl").open("x", encoding="utf-8") as game_file,
        gzip.open(ROOT / f"phase{phase}-observations.jsonl.gz", "xt", encoding="utf-8") as obs_file,
        zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_STORED) as archive,
    ):
        count = 0
        for n, chain in records(root, phase):
            j, i = divmod(n, 5)
            seed = plan[seed_key] + j
            final = chain[-1]
            checkpoint_count += len(chain)
            for saved in chain:
                if saved["id"] != f"{j}/{i}" or saved["model"] != i or saved["seed"] != seed:
                    raise ValueError("Game identity differs")
                if phase == "618" and saved["model_sha256"] != [
                    plan["models"][i][k]["sha256"] for k in ("stage1", "stage2")
                ]:
                    raise ValueError("6.18 model identity differs")
                if phase == "616r" and saved["stage1_sha256"] != weight_hashes[i]:
                    raise ValueError("6.16R stage1 identity differs")
            state = normalize(final, phase)
            p = state["prefix"]
            chance, ties = streams(seed)
            pb, ps = replay(initial(chance), 0, 0, np.array(p["actions"], np.int8), chance)
            prefix_moves += len(p["actions"])
            for saved in chain:
                check_saved(normalize(saved, phase)["prefix"], pb, ps, p["actions"], 0)
            prefix_sha = hashlib.sha256(bytes(p["actions"])).hexdigest()
            identities.append(
                {
                    "model_sha256": models[i]["sha256"],
                    "seed": seed,
                    "prefix_action_sha256": prefix_sha,
                }
            )
            count += 1
            if not p["reached"]:
                if np.max(pb) >= 12 or (not p["over"] and len(p["actions"]) != 12000):
                    raise ValueError("No-arrival end reason inconsistent")
                continue
            t = len(p["actions"])
            if pb[-1].max() != 12 or np.any(pb[:-1] >= 12):
                raise ValueError("Not the first 4096")
            arrival = state["arrival_rng"] if phase == "616r" else state["arrival"]
            ckey, tkey = (
                ("chance", "ties") if phase == "616r" else ("chance_rng_state", "tie_rng_state")
            )
            if arrival[ckey] != rng_state(seed, 2 * (t + 2)) or arrival[tkey] != rng_state(
                seed + 2**40, t
            ):
                raise ValueError("Saved arrival RNG differs")
            if phase != "616r":
                if (
                    arrival["board"] != p["board"]
                    or arrival["score"] != p["score"]
                    or arrival["step"] != t
                    or arrival["seed"] != seed
                    or arrival["paid_2048"] != p["paid"]
                ):
                    raise ValueError("Arrival checkpoint differs")
                if phase == "614" and (
                    arrival["model"] != i or arrival["model_sha256"] != models[i]["sha256"]
                ):
                    raise ValueError("Arrival model differs")
            b = state["branches"]["A"] if phase == "616r" else state["A"]
            actions = np.array(b["actions"], np.int8)
            boards, scores = replay(pb[-1], int(ps[-1]), t, actions, chance)
            for saved in chain:
                s = normalize(saved, phase)
                saved_branch = s.get("branches", {}).get("A") if phase == "616r" else s.get("A")
                if saved_branch is not None:
                    check_saved(saved_branch, boards, scores, b["actions"], t)
            f, moves, q, nodes = trajectory_features(weights[i], boards, actions, ties, t)
            if b["nodes"] != int(nodes[:-1].sum()):
                raise ValueError("Recorded A search node total differs")
            if not b["over"] and t + len(actions) != 12000:
                raise ValueError("Unknown end reason")
            first = np.flatnonzero(boards.max(axis=1) >= 13)
            first8192 = int(first[0]) if len(first) else None
            successes += first8192 is not None
            meta = {
                "phase": phase,
                "id": final["id"],
                "model": i,
                "seed": seed,
                "model_sha256": models[i]["sha256"],
                "prefix_action_sha256": prefix_sha,
                "arrival_step": t,
                "post_moves": len(actions),
                "first8192_relative": first8192,
                "natural_end": b["over"],
                "final_score": b["score"],
                "final_max_tile": 1 << int(boards[-1].max()),
                "outcome": "success"
                if first8192 is not None
                else "failure"
                if b["over"]
                else "censored",
                "archive_key": f"{n:05d}.npz",
            }
            feature_means = []
            for col in f.T:
                valid = col[np.isfinite(col)]
                feature_means.append(float(valid.mean()) if len(valid) else None)
            meta["within_game_means"] = dict(zip(NAMES, feature_means, strict=True))
            blocked = np.flatnonzero((f[:, 8] > 0) & (f[:, 9] == 0))
            dangerous = np.flatnonzero(
                (f[:, 0] <= 2) & (f[:, 2] <= 2) & (len(actions) - np.arange(len(f)) >= 500)
            )
            meta["example_candidates"] = {
                "blocked": int(blocked[0]) if len(blocked) else None,
                "danger_survived": int(dangerous[0]) if len(dangerous) else None,
                "empty_change_500": float(f[500, 0] - f[0, 0]) if len(f) > 500 else None,
                "arrival_empty": int(f[0, 0]),
            }
            payload = io.BytesIO()
            np.savez_compressed(
                payload,
                boards=boards,
                scores=scores,
                actions=actions,
                features=f,
                action_features=moves,
                q_recomputed=q,
            )
            archive.writestr(meta["archive_key"], payload.getvalue())
            games.append(meta)
            line(game_file, meta)
            points = [(f"T+{k}", k) for k in LANDMARKS]
            if b["over"]:
                points += [(f"end-{k}", len(actions) - k) for k in BEFORE]
            if first8192 is not None:
                points += [(f"8192-{k}", first8192 - k) for k in BEFORE]
            for label, offset in points:
                obs = observation(meta, label, offset, boards, scores, f, actions)
                observations.append(obs)
                line(obs_file, obs)
            post_boards += len(boards)
            if len(games) % 100 == 0:
                print(f"phase={phase} arrivals={len(games)} boards={post_boards}", flush=True)
    if count != 2000 or len(games) != expected_arrivals or successes != expected_successes:
        raise ValueError("Historical denominator/outcome mismatch")
    for w, expected in zip(weights, weight_hashes, strict=True):
        if hashlib.sha256(w.tobytes()).hexdigest() != expected:
            raise ValueError("Frozen weights changed")
    verification = {
        "phase": phase,
        "normal_start_games_verified": count,
        "arrival_games": len(games),
        "successes": successes,
        "failures": sum(g["outcome"] == "failure" for g in games),
        "censored": sum(g["outcome"] == "censored" for g in games),
        "checkpoints_verified": checkpoint_count,
        "prefix_moves_replayed": prefix_moves,
        "post_boards_analyzed": post_boards,
        "post_moves_replayed": post_boards - len(games),
        "q_values": "unrecorded; recomputed by unchanged fixed action_values2",
        "per_move_board_and_score": "unrecorded; deterministic reconstruction",
        "end_rng_state": "unrecorded; indexed stream position reconstructed only",
        "recorded_arrival_rng": "verified",
        "seconds": time.monotonic() - started,
        "archive": str(archive_path),
        "archive_sha256": digest(archive_path),
    }
    write_json(ROOT / f"phase{phase}-verification.json", verification)
    write_json(ROOT / f"phase{phase}-identities.json", identities)
    return games, observations, verification


def main():
    lock = json.loads((ROOT / "protocol-lock.json").read_text())
    if digest(Path(lock["path"])) != lock["sha256"]:
        raise ValueError("Pre-analysis protocol changed")
    write_json(
        ROOT / "schema.json",
        {
            "feature_names": NAMES,
            "action_feature_columns": [
                "empty_delta_before_spawn",
                "empty_delta_after_spawn",
                "merge_count",
                "merge_score",
            ],
            "board_encoding": "row-major log2 ranks; empty=0",
            "actions": ["up", "right", "down", "left"],
            "trajectory_rows": "T=0 through natural end inclusive",
            "npz_missing": "NaN; illegal q=-inf; JSON missing=null",
            "protocol_sha256": lock["sha256"],
        },
    )
    from scripts.summarize_phase620 import cross_phase, examples, summarize

    all_identities = {}
    totals = []
    for args in PHASES:
        games, observations, verification = phase_analysis(*args)
        phase = args[0]
        write_json(ROOT / f"phase{phase}-summary.json", summarize(games, observations))
        write_json(ROOT / f"phase{phase}-examples.json", examples(phase, games))
        all_identities[phase] = json.loads((ROOT / f"phase{phase}-identities.json").read_text())
        totals.append(verification)
    write_json(ROOT / "cross-phase.json", cross_phase(all_identities))
    write_json(
        ROOT / "analysis.json",
        {
            "phases": totals,
            "normal_games": sum(v["normal_start_games_verified"] for v in totals),
            "arrivals": sum(v["arrival_games"] for v in totals),
            "boards": sum(v["post_boards_analyzed"] for v in totals),
            "successes": sum(v["successes"] for v in totals),
            "pooled_inference": False,
        },
    )
    print("All recorded-action diagnostics completed", flush=True)


if __name__ == "__main__":
    main()
