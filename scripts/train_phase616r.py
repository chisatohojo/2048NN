"""Preregistered online Stage-2 SARSA, with immutable batch checkpoints."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint, save_checkpoint  # noqa: E402
from learning_2048_phase61.onpolicy import learn_segment  # noqa: E402
from scripts.experiment_phase613 import digest, rng_state  # noqa: E402
from scripts.experiment_phase614 import new_game, run_segment  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402

ROOT = Path("runs/phase616r-main")


def check(plan):
    for path, expected in plan["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    for item in plan["models"].values():
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("Frozen source model changed")


def prefix(weights, seed, threshold, budget):
    chance, ties = streams(seed)
    game = new_game(initial(chance))
    while not game["over"] and not game["reached"] and len(game["actions"]) < 12000:
        game = run_segment(game, weights, chance, ties, False, True, threshold, budget)
    return game


def train_branch(weights, board, seed, step_limit):
    chance = np.random.default_rng(seed).random((step_limit+1, 2))
    ties = np.random.default_rng(seed+2**40).random(step_limit+2)
    before_hash = hashlib.sha256(weights.tobytes()).hexdigest()
    before = time.perf_counter()
    out = learn_segment(weights, np.array(board, np.int8), True, -1,
                        chance, ties, 0, step_limit, 0.1)
    if not np.isfinite(out[4]).all() or not np.isfinite(weights).all():
        raise FloatingPointError("Nonfinite Stage 2")
    if out[8] != 0 or out[6] != out[7]:
        raise ValueError("Unexpected bonus after 4096")
    bins = np.array([0, 1, 10, 100, 1000, 10000, 100000, 1e8], dtype=np.float64)
    return {"seed": seed, "updates": len(out[3]), "terminal": bool(out[-1]),
            "actions": out[3].tolist(),
            "weights_before_sha256": before_hash,
            "weights_after_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
            "truncated": not bool(out[-1]), "pending_action": int(out[2]),
            "initial_empty": int(np.count_nonzero(np.array(board) == 0)),
            "final_empty": int(np.count_nonzero(out[0] == 0)),
            "final_max_tile": 1 << int(np.max(out[0])),
            "afterstate_feature_updates": out[5].tolist(), "learning_reward": int(out[6]),
            "game_score": int(out[7]), "bonus": int(out[8]),
            "mean_abs_td": float(np.mean(np.abs(out[4]))),
            "max_abs_td": float(np.max(np.abs(out[4]))),
            "abs_td_histogram_edges": bins.tolist(),
            "abs_td_histogram": np.histogram(np.abs(out[4]), bins=bins)[0].tolist(),
            "seconds": time.perf_counter()-before}


def train(plan, started, previous):
    train_root = ROOT / "train"
    train_root.mkdir(parents=True, exist_ok=True)
    marker = train_root / "batch-inflight.json"
    if marker.exists():
        raise RuntimeError("Unresolved training batch marker; preserve and inspect")
    store = Store(train_root / "records")
    records = list(store.iter_records())
    batch_size = plan["batch_size"]
    batches = (plan["train_games_per_model"]+batch_size-1)//batch_size
    for k, (ref, record) in enumerate(records):
        if (ref["index"] != k or ref["sequence"] != 0
                or record["id"] != f"{k//batches}/{k%batches}"):
            raise ValueError("Training checkpoint sequence mismatch")
        if digest(train_root / record["checkpoint"]) != record["checkpoint_sha256"]:
            raise ValueError("Training checkpoint hash mismatch")
    saved = {r["checkpoint"] for _, r in records}
    if {p.name for p in train_root.glob("*.npz")} != saved:
        raise RuntimeError("Uncommitted model file; preserve and inspect")
    proc = psutil.Process()
    for batch_index in range(len(records), 5*batches):
        model_index, batch = divmod(batch_index, batches)
        source_info = plan["models"][str(model_index)]
        stage1, _ = load_checkpoint(source_info["path"])
        immutable_hash = hashlib.sha256(stage1.tobytes()).hexdigest()
        stage1.flags.writeable = False
        if batch:
            previous_record = records[-1][1]
            weights, meta = load_checkpoint(train_root / previous_record["checkpoint"])
            if meta["model"] != model_index or meta["next_source"] != batch*batch_size:
                raise ValueError("Training resume metadata mismatch")
            updates = meta["updates"]
        else:
            weights = stage1.copy()
            updates = 0
        elapsed = previous+time.monotonic()-started
        if elapsed >= plan["limits"]["seconds"]-60:
            print("Time budget reached at batch boundary", flush=True)
            return False
        if proc.memory_info().rss > plan["limits"]["rss_bytes"]:
            raise RuntimeError("RSS limit")
        with marker.open("x", encoding="utf-8") as f:
            json.dump({"batch_index": batch_index, "elapsed": elapsed}, f)
            f.flush()
            os.fsync(f.fileno())
        games = []
        end_source = min((batch+1)*batch_size, plan["train_games_per_model"])
        for j in range(batch*batch_size, end_source):
            if (previous+time.monotonic()-started >= plan["limits"]["seconds"]-10
                    or proc.memory_info().rss > plan["limits"]["rss_bytes"]):
                raise RuntimeError("Resource limit inside batch; marker retained")
            source_seed = plan["train_seed_start"]+j
            p = prefix(stage1, source_seed, plan["threshold"], plan["node_budget"])
            game = {"source_id": f"{model_index}/{j}", "seed": source_seed,
                    "model_sha256": source_info["sha256"], "prefix": p, "branches": []}
            if p["reached"]:
                step = len(p["actions"])
                game["arrival_rng"] = {"chance": rng_state(source_seed, 2*(step+2)),
                                       "ties": rng_state(source_seed+2**40, step)}
                if not p["over"]:
                    for branch in range(2):
                        available = plan["updates_per_model"]-updates
                        if available <= 0:
                            game["branches"].append({"skipped": "update_cap"})
                            continue
                        branch_seed = plan["branch_seed_start"]+model_index*1000+j*2+branch
                        limit = min(12000-step, available)
                        if limit <= 0:
                            game["branches"].append({"skipped": "move_cap"})
                            continue
                        record = train_branch(weights, p["board"], branch_seed, limit)
                        record["truncation_reason"] = (None if record["terminal"] else
                            "update_cap" if available <= 12000-step else "move_cap")
                        updates += record["updates"]
                        game["branches"].append(record)
            games.append(game)
        if hashlib.sha256(stage1.tobytes()).hexdigest() != immutable_hash:
            raise ValueError("Stage 1 mutated")
        elapsed = previous+time.monotonic()-started
        name = f"model-{model_index}-batch-{batch:02d}.npz"
        meta = {"model": model_index, "next_source": end_source, "updates": updates,
                "source_model_sha256": source_info["sha256"], "games": games,
                "elapsed": elapsed, "wall": time.time()}
        model_hash = save_checkpoint(train_root / name, weights, meta)
        with (train_root / name).open("rb+") as checkpoint:
            os.fsync(checkpoint.fileno())
        if digest(train_root / name) != model_hash:
            raise ValueError("Model readback changed")
        entry = {"id": f"{model_index}/{batch}", "checkpoint": name,
                 "checkpoint_sha256": model_hash, "elapsed": elapsed, "wall": meta["wall"],
                 "updates": updates, "rss": proc.memory_info().rss}
        store.save(batch_index, 0, entry)
        records.append(({"index": batch_index, "sequence": 0}, entry))
        marker.unlink()
        if batch_index % 5 == 4:
            check(plan)
            size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            if size > 1900000000:
                raise RuntimeError("Artifact budget")
            print(f"training batches={batch_index+1}/{5*batches} "
                  f"elapsed={elapsed:.1f}s bytes={size}", flush=True)
    return True
