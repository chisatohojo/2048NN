"""Recover recorded weights/decisions, never collect a game or train a model."""
# ruff: noqa: E501

import io
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.search import choose
from learning_2048.afterstate.value import tiles
from learning_2048.cinema.story import goal_index, motion, series, validate_story
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.analyze_phase713 import verified_replay
from scripts.phase613r_store import Store, sha
from scripts.phase723_learning import indices, search, tuple_predict

OUT = Path("runs/cinema/movie.json")
ROOT = Path("artifacts/cinema")
BASES = (0, 250, 500, 1000, 2000, 3000, 3500, 4000)


def read(p):
    return json.loads(Path(p).read_bytes())


def folder(b, episode):
    if episode < 500:
        return Path(f"runs/phase724/study/D-{b}")
    if episode < 3000:
        return Path(f"runs/phase726/study/phase726-nt-online-{b}")
    if episode < 3500:
        return Path(f"runs/phase729/study/phase729-A-{b}")
    return Path(f"runs/phase731/study/phase731-A-{b}")


def cp_path(b, completed):
    return folder(b, completed - 1) / "checkpoints" / f"{completed:05d}-00000.data"


def state(b, completed):
    if completed == 0:
        p = folder(b, 0) / "models/00000-00000.data"
        d = read(p)
        raw = unbinary(d["weights"])
        assert sha(raw) == d["sha256"]
        return (
            np.frombuffer(raw, np.float32).reshape(17, 65536).copy(),
            np.random.default_rng(d["spec"]["exploration_seed"]),
            0,
            p,
        )
    p = cp_path(b, completed)
    d = read(p)
    saved = torch.load(
        io.BytesIO(zlib.decompress(unbinary(d["learner"]["state"]))),
        map_location="cpu",
        weights_only=True,
    )
    rng = np.random.default_rng()
    rng.bit_generator.state = d["learner"]["exploration_rng"]
    assert d["complete_games"] == completed
    return saved["online"]["weight"].numpy().copy(), rng, d["learner"]["updates"], p


def frame(pre, post, after, score, action, packed, w, depth, td, explore, updates, step):
    ch = candidates(pre)
    q = search(ch, w, True, depth)[0]
    ids = indices(after[None])[0]
    values = [float(w[p, i]) for p, i in enumerate(ids)]
    m = motion(tiles(pre), action)
    assert m["after"] == tiles(after) and m["legal"]
    return {
        "board": tiles(post),
        "pre": tiles(pre),
        "after": tiles(after),
        "score": int(score),
        "action": int(action),
        "q": [float(v) if np.isfinite(v) else None for v in q],
        "addresses": ids.tolist(),
        "contributions": values,
        "value": sum(values),
        "td": td,
        "explore": explore,
        "updates": int(updates),
        "step": int(step),
        "spawn": [(int(packed) >> 2) & 15, 4 if int(packed) & 64 else 2],
        "motion": m["paths"],
        "reward": m["reward"],
    }


def initial_frame(board, w, updates, step=0, depth=1):
    ch = candidates(board)
    q = search(ch, w, True, depth)[0]
    ids = indices(board[None])[0]
    values = [float(w[p, i]) for p, i in enumerate(ids)]
    return {
        "board": tiles(board),
        "pre": tiles(board),
        "after": tiles(board),
        "score": 0,
        "action": None,
        "q": [float(v) if np.isfinite(v) else None for v in q],
        "addresses": ids.tolist(),
        "contributions": values,
        "value": sum(values),
        "td": None,
        "explore": None,
        "updates": int(updates),
        "step": step,
        "spawn": None,
        "motion": [],
        "reward": 0,
    }


def training_clip(b, base, selected, refs, sources):
    w, rng, updates, checkpoint = state(b, base)
    sources[str(checkpoint)] = sha(checkpoint.read_bytes())
    result = []
    for episode in range(base, selected + 1):
        path = Path(refs[episode]["path"])
        row = read(path)
        g = row["game"]
        pre, after, scores, *_ = verified_replay(
            g, {"step_cap": 12000}, g["individual_id"], episode, g["seed"]
        )
        tape = unbinary(g["moves_b64"])
        start = 0 if base == 0 else max(0, len(after) - 96)
        end = min(len(after), 96) if base == 0 else len(after)
        if episode == selected:
            # Crop initial frame is replaced with the exact state at the crop boundary below.
            result = []
        for i, (af, record) in enumerate(zip(after, row["updates"], strict=True)):
            action = tape[i] & 3
            ch = candidates(pre[i])
            exploratory = bool(rng.random() < 0.1)
            if exploratory:
                assert int(rng.choice(np.flatnonzero(ch[2]))) == action
            elif episode == selected and start <= i < end:
                assert choose(search(ch, w, True, 1)[0], ch[2]) == action
            value = float(tuple_predict(af[None], w)[0])
            assert value == record["value"], (path, i, value, record["value"])
            assert record["update"] == updates + 1
            if episode == selected and i == start:
                first = initial_frame(pre[i], w, updates, i)
                first["score"] = int(scores[i])
                result.append(first)
            if episode == selected and start <= i < end:
                target = (
                    float(search(candidates(pre[i + 1]), w, True, 1)[0].max())
                    if candidates(pre[i + 1])[2].any()
                    else 0.0
                )
                assert target == record["target"]
                result.append(
                    frame(
                        pre[i],
                        pre[i + 1],
                        af,
                        scores[i + 1],
                        action,
                        tape[i],
                        w,
                        1,
                        record["target"] - record["value"],
                        exploratory,
                        updates + 1,
                        i + 1,
                    )
                )
            delta = 0.1 * (record["target"] - record["value"]) / 17
            for p, a in enumerate(indices(af[None])[0]):
                w[p, a] = w[p, a] + delta
            updates += 1
    return {
        "frames": result,
        "episode": selected + 1,
        "lineage": b,
        "source": refs[selected]["path"],
        "source_sha256": refs[selected]["sha256"],
        "checkpoint": str(checkpoint),
        "crop_start": result[0]["step"],
        "crop_end": result[-1]["step"],
        "source_steps": refs[selected]["steps"],
        "depth": 1,
        "mode": "training",
    }


def main():
    cpu, wall = time.process_time(), time.perf_counter()
    histories, rows, sources = [], [], {}
    for b in range(3):
        records = []
        for start in (0, 500, 3000, 3500):
            for ref, row in Store(folder(b, start) / "games").iter_records():
                g = row["game"]
                assert ref["index"] == len(records) and len(row["updates"]) == g["step_count"]
                records.append(
                    {
                        "path": str(folder(b, start) / "games" / ref["data"]),
                        "sha256": ref["sha256"],
                        "score": g["score"],
                        "max": g["max_tile"],
                        "steps": g["step_count"],
                    }
                )
        assert len(records) == 5000
        rows.append(records)
        histories.append(
            series(
                [r["score"] for r in records],
                [r["max"] for r in records],
                [r["steps"] for r in records],
            )
        )
        print("verified source history", b, len(records), flush=True)
        # Verify every continuation edge before composing the film.
        for end, parent in ((1000, 500), (3500, 3000), (4000, 3500), (5000, 3500)):
            child = read(cp_path(b, end))
            assert child["parent_checkpoint_sha256"] == sha(cp_path(b, parent).read_bytes())
    picks = [
        0 if base == 0 else base + max(range(20), key=lambda j: rows[0][base + j]["score"])
        for base in BASES
    ]
    clips, scenes = (
        {},
        [
            {"kind": "opening", "duration": 6},
            {"kind": "countdown", "duration": 3},
            {"kind": "untrained", "duration": 6},
        ],
    )
    previous_global = previous_episode = 0
    for base, selected in zip(BASES, picks, strict=True):
        ids = []
        for b in range(3):
            name = f"train-{base}-{b}"
            clips[name] = training_clip(b, base, selected, rows[b], sources)
            ids.append(name)
            print("recovered authentic clip", name, selected + 1, flush=True)
        primary = clips[ids[0]]
        global_start = (histories[0][selected - 1][4] if selected else 0) + primary["crop_start"]
        skipped = global_start - previous_global
        if skipped:
            scenes.append(
                {
                    "kind": "montage",
                    "duration": 5,
                    "episode": selected + 1,
                    "from_episode": previous_episode,
                    "skipped_games": max(0, selected - previous_episode),
                    "skipped_operations": skipped,
                }
            )
        scenes.append(
            {
                "kind": "training",
                "duration": (len(primary["frames"]) - 1) * 0.16 + 3,
                "clips": ids,
                "episode": selected + 1,
                "lineage": 0,
                "depth": 1,
                "skipped_operations": skipped,
            }
        )
        previous_global = global_start + len(primary["frames"]) - 1
        previous_episode = selected + 1
    # The first chronological 4096 record of predeclared lineage 0, never a model switch.
    results = read("artifacts/phase735/evaluation-results-final.json")
    p0 = results["conditions"]["phase731-A-0-games-5000"]
    slot = next(i for i, score in enumerate(p0["flags"]["4096"]) if score)
    goal = None
    final_ids, final_models = [], []
    for b in range(3):
        model = results["conditions"][f"phase731-A-{b}-games-5000"]["model"]
        sources[model["path"]] = sha(Path(model["path"]).read_bytes())
        sources[model["checkpoint_path"]] = sha(Path(model["checkpoint_path"]).read_bytes())
        w = np.frombuffer(unbinary(read(model["path"])["weights"]), np.float32).reshape(17, 65536)
        assert sha(w.tobytes()) == model["model_sha256"]
        path = Path("runs/phase735/evaluation", model["id"], f"{slot:05d}-00000.data")
        row = read(path)
        assert row["model_sha256"] == model["model_sha256"]
        g = row["game"]
        pre, after, scores, *_ = verified_replay(
            g, {"step_cap": 12000}, g["individual_id"], slot, g["seed"]
        )
        tape = unbinary(g["moves_b64"])
        if b == 0:
            goal = next(i + 1 for i, a in enumerate(after) if a.max() >= 12)
        end = goal if b == 0 else min(goal, len(after))
        updates = read(model["checkpoint_path"])["learner"]["updates"]
        assert updates == histories[b][-1][4]
        frames = [initial_frame(pre[0], w, updates, depth=2)]
        for i in range(end):
            q = search(candidates(pre[i]), w, True, 2)[0]
            assert choose(q, candidates(pre[i])[2]) == (tape[i] & 3)
            frames.append(
                frame(
                    pre[i],
                    pre[i + 1],
                    after[i],
                    scores[i + 1],
                    tape[i] & 3,
                    tape[i],
                    w,
                    2,
                    None,
                    False,
                    updates,
                    i + 1,
                )
            )
        name = f"attack-{b}"
        clips[name] = {
            "frames": frames,
            "lineage": b,
            "episode": 5000,
            "source": str(path),
            "source_sha256": sha(path.read_bytes()),
            "seed": str(g["seed"]),
            "model_sha256": model["model_sha256"],
            "mode": "frozen",
            "depth": 2,
        }
        final_ids.append(name)
        final_models.append(model)
    main_frames = clips[final_ids[0]]["frames"]
    assert goal_index(main_frames) == len(main_frames) - 1
    times, t, reached2048 = [0], 0.0, False
    for i, f in enumerate(main_frames[1:], 1):
        t += 0.11 if max(f["board"]) < 2048 else 0.16
        if len(main_frames) - i < 16:
            t += 0.28
        if max(f["board"]) >= 2048 and not reached2048:
            t += 3
            reached2048 = True
        times.append(t)
    skipped_tail = histories[0][-1][4] - previous_global
    scenes.extend(
        [
            {
                "kind": "montage",
                "duration": 6,
                "episode": 5000,
                "from_episode": previous_episode,
                "skipped_games": 5000 - previous_episode,
                "skipped_operations": skipped_tail,
            },
            {"kind": "frozen", "duration": 7},
            {
                "kind": "attack",
                "duration": t + 2,
                "times": times,
                "clips": final_ids,
                "depth": 2,
                "updates_enabled": False,
            },
            {"kind": "goal", "duration": 6},
            {"kind": "ending", "duration": 12},
        ]
    )
    elapsed = 0
    for scene in scenes:
        scene["start"] = elapsed
        elapsed += scene["duration"]
    initial = read(folder(0, 0) / "models/00000-00000.data")
    data = {
        "schema": 1,
        "main_lineage": 0,
        "title": "2048 / THE LEARNING JOURNEY",
        "duration": elapsed,
        "resolution": [1920, 1080],
        "fps_target": 60,
        "patterns": PATTERNS.tolist(),
        "histories": histories,
        "clips": clips,
        "scenes": scenes,
        "initial_model_sha256": initial["sha256"],
        "final": {
            "training_games": 5000,
            "updates": read(final_models[0]["checkpoint_path"])["learner"]["updates"],
            "cpu_seconds": read(final_models[0]["checkpoint_path"])["cumulative_cpu_seconds"],
            "goal_score": main_frames[-1]["score"],
            "max_tile": 4096,
            "goal_step": goal,
            "source": clips[final_ids[0]]["source"],
            "seed": clips[final_ids[0]]["seed"],
            "model_sha256": final_models[0]["model_sha256"],
            "method": "N-Tuple / 1-step online TD / alpha0.1 / epsilon0.1 training / frozen2-step evaluation",
        },
        "disclosure": {
            "main_lineage_fixed": True,
            "training_depth": 1,
            "attack_depth": 2,
            "training_max_tile": histories[0][-1][3],
            "new_training_games": 0,
            "new_evaluation_games": 0,
            "clip_selection": "Lineage0 fixed before selection. First game, then highest score among first20 games after each archived checkpoint; displayed in increasing original episode order. Reference lineages use same episode number. Full5000-game curves are unselected.",
            "internals": "Recovered from archived checkpoint weights plus recorded TD deltas; displayed choices/values/targets/RNG verified. Contributions sum V of selected afterstate, not the entire two-step Q.",
        },
    }
    validate_story(data)
    with OUT.open("x", encoding="utf8") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    audit = {
        "passed": True,
        "archive": str(OUT),
        "archive_sha256": sha(OUT.read_bytes()),
        "duration_seconds": elapsed,
        "source_histories_games": [len(x) for x in histories],
        "displayed_clips": len(clips),
        "source_checkpoints_and_models": sources,
        "source_records": rows,
        "goal": data["final"],
        "disclosure": data["disclosure"],
        "cpu_seconds": time.process_time() - cpu,
        "seconds": time.perf_counter() - wall,
        "new_training_games": 0,
        "new_evaluation_games": 0,
    }
    with (ROOT / "material-audit.json").open("x", encoding="utf8") as f:
        json.dump(audit, f, indent=2)
    print(
        json.dumps(
            {
                k: v
                for k, v in audit.items()
                if k not in ("source_records", "source_checkpoints_and_models")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
