"""Paired A/Z/B validation and evaluation, using immutable event checkpoints."""

import hashlib
import json
import os
import time

import psutil

from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase61.two_stage import TwoStagePolicy
from scripts.experiment_phase613 import rng_state
from scripts.experiment_phase614 import new_game, run_segment
from scripts.phase613_core import streams
from scripts.phase613r_store import Store
from scripts.train_phase616r import ROOT, check, prefix


def play_branch(weights, arrival, chance, ties, plan):
    step = len(arrival["actions"])
    g = new_game(arrival["board"], arrival["score"], arrival["paid"], step)
    g["over"] = arrival["over"]
    while not g["over"] and step+len(g["actions"]) < 12000:
        g = run_segment(g, weights, chance, ties, False, False,
                        plan["threshold"], plan["node_budget"])
    return g


def evaluate_game(policy, initial_stage2, seed, plan):
    chance, ties = streams(seed)
    p = prefix(policy.stage1, seed, plan["threshold"], plan["node_budget"])
    result = {"prefix": p, "branches": {}, "arrival_rng": None}
    if p["reached"]:
        step = len(p["actions"])
        result["arrival_rng"] = {"chance": rng_state(seed, 2*(step+2)),
                                 "ties": rng_state(seed+2**40, step)}
        for name, weights in (("A", policy.stage1), ("Z", initial_stage2), ("B", policy.stage2)):
            result["branches"][name] = play_branch(weights, p, chance, ties, plan)
        a, z = result["branches"]["A"], result["branches"]["Z"]
        for key in ("actions", "board", "score", "ranks", "empty", "nodes", "over"):
            if a[key] != z[key]:
                raise ValueError("A/Z equivalence failure")
    return result


def evaluation(plan, started, previous, name, seed_start, seed_count):
    root = ROOT / name
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "game-inflight.json"
    if marker.exists():
        raise RuntimeError("Unresolved evaluation marker; preserve and inspect")
    store = Store(root / "records")
    completed = 0
    for n, (ref, item) in enumerate(store.iter_records()):
        if ref["index"] != n or ref["sequence"] != 0 or item["id"] != f"{n//5}/{n%5}":
            raise ValueError("Evaluation checkpoint gap or duplicate")
        completed = n+1
    proc = psutil.Process()
    policies = []
    initial_copies = []
    for i in range(5):
        one, _ = load_checkpoint(plan["models"][str(i)]["path"])
        path = ROOT / "train" / f"model-{i}-batch-29.npz"
        two, metadata = load_checkpoint(path)
        if metadata["model"] != i or metadata["next_source"] != 300:
            raise ValueError("Trained model metadata mismatch")
        policy = TwoStagePolicy(one, two)
        z_policy = TwoStagePolicy(one)
        policy.stage2.flags.writeable = False
        z_policy.stage2.flags.writeable = False
        if hashlib.sha256(z_policy.stage2.tobytes()).hexdigest() != policy.stage1_sha256:
            raise ValueError("Untrained stage 2 differs from Stage 1")
        policies.append(policy)
        initial_copies.append(z_policy.stage2)
    frozen = [(p.stage1_sha256, hashlib.sha256(p.stage2.tobytes()).hexdigest()) for p in policies]
    for n in range(completed, 5*seed_count):
        j, i = divmod(n, 5)
        seed = seed_start+j
        elapsed = previous+time.monotonic()-started
        if elapsed >= plan["limits"]["seconds"]-30:
            print(f"{name}: time budget reached", flush=True)
            return False
        if proc.memory_info().rss > plan["limits"]["rss_bytes"]:
            raise RuntimeError("RSS limit")
        with marker.open("x", encoding="utf-8") as f:
            json.dump({"id": f"{j}/{i}", "seed": seed, "elapsed": elapsed}, f)
            f.flush()
            os.fsync(f.fileno())
        result = evaluate_game(policies[i], initial_copies[i], seed, plan)
        if (hashlib.sha256(policies[i].stage1.tobytes()).hexdigest(),
                hashlib.sha256(policies[i].stage2.tobytes()).hexdigest()) != frozen[i]:
            raise ValueError("Weights changed during evaluation")
        elapsed = previous+time.monotonic()-started
        item = {"id": f"{j}/{i}", "seed": seed, "model": i, "result": result,
                "stage1_sha256": frozen[i][0], "stage2_sha256": frozen[i][1],
                "elapsed": elapsed, "wall": time.time(), "rss": proc.memory_info().rss}
        store.save(n, 0, item)
        marker.unlink()
        if (n+1) % 25 == 0:
            check(plan)
            size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            if size > 1900000000:
                raise RuntimeError("Output budget")
            print(f"{name} games={n+1}/{5*seed_count} elapsed={elapsed:.1f}s bytes={size}",
                  flush=True)
    return True
