"""Resume Phase 6.13 without touching the original journal or checkpoint files."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from scripts.experiment_phase613 import check_inputs, digest  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_engine import event, segment  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402

OLD = Path("runs/phase613-independent")
ROOT = Path("runs/phase613r-continuation")
BASE_EVENTS = "2ff9b677b6824b6755f9c06732386f337b1e9ce17a22a8385f44c146015277a9"
BASE_PENDING = "3adbb5ff16b620f7685c992abbb4c70e0ff2c824d7d4cd8b11134974e0761270"


def persist_segment(store, index, seq, state, weights, chance, ties, elapsed, rss):
    tick = time.perf_counter()
    updated = segment(state, weights, chance, ties, elapsed)
    updated["inference_seconds"] += time.perf_counter() - tick
    if updated["over"] or len(updated["actions"]) == 12000:
        updated["_event"] = event(updated, rss)
    updated["_wall"] = time.time()
    store.save(index, seq, updated)
    return updated


def audit(plan):
    check_inputs(plan)
    if (digest(OLD / "events.jsonl") != BASE_EVENTS
            or digest(OLD / "checkpoint.tmp") != BASE_PENDING):
        raise ValueError("Original evidence changed")
    if digest(OLD / "checkpoint.json") != (
        "be1fc6635e6d126c89e6228b9a44615799bfac4eea8a9444474061a412cae3bb"
    ):
        raise ValueError("Original checkpoint changed")
    rows = [json.loads(x) for x in (OLD / "events.jsonl").read_text().splitlines()]
    if len(rows) != 368 or [r["id"] for r in rows] != [f"{n//5}/{n%5}" for n in range(368)]:
        raise ValueError("Original event sequence changed")
    previous = 0.0
    for n, row in enumerate(rows):
        if (row["model"] != n % 5 or row["seed"] != plan["seed_start"] + n // 5
                or row["over"] == row["truncated"] or not 0 < row["steps"] <= 12000
                or (row["truncated"] and row["steps"] != 12000) or row["score"] < 0
                or row["elapsed"] < previous or len(row["action_sha256"]) != 64
                or any(x is not None and not 0 < x <= row["steps"]
                       for x in row["first"].values())):
            raise ValueError(f"Invalid original event {n}")
        previous = row["elapsed"]
    return rows


def verify_pending(plan, weights):
    old = json.loads((OLD / "checkpoint.json").read_text())
    new = json.loads((OLD / "checkpoint.tmp").read_text())
    chance, ties = streams(old["seed"])
    s = {**old, "board": initial(chance).tolist(), "score": 0, "paid": False,
         "actions": [], "ranks": [], "empty": [], "scores": [], "high": [],
         "nodes": 0, "over": False, "model_sha256": plan["models"]["3"]["sha256"]}
    a = segment(s, weights, chance, ties, old["elapsed"])
    b = segment(a, weights, chance, ties, new["elapsed"])
    for key in ("board", "score", "paid", "actions", "ranks", "empty", "scores", "high",
                "nodes", "over"):
        if a[key] != old[key] or b[key] != new[key]:
            raise ValueError(f"Pending checkpoint replay mismatch: {key}")


def main():
    started = time.monotonic()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Committed recovery and clean worktree required")
    plan = json.loads(Path("configs/phase613-preregistration.json").read_text())
    recovery = json.loads(Path("configs/phase613r-recovery.json").read_text())
    for p, sha in recovery["source_sha256"].items():
        if digest(p) != sha:
            raise ValueError(f"Recovery source changed: {p}")
    if digest("runs/phase613r-evidence/manifest.json") != recovery["evidence_manifest_sha256"]:
        raise ValueError("Evidence manifest changed")
    manifest = json.loads(Path("runs/phase613r-evidence/manifest.json").read_text())
    for item in manifest["files"]:
        if digest(item["source"]) != item["sha256"] or digest(item["copy"]) != item["sha256"]:
            raise ValueError("Evidence copy or original changed")
    audit(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        st = Store(ROOT / "records")
        last_index, last_seq, last = 367, -1, None
        for ref, state in st.iter_records():
            index, seq = ref["index"], ref["sequence"]
            if index == last_index:
                expected_seq = last_seq + 1
            elif index == last_index + 1 and (last is None or "_event" in last):
                expected_seq = 0
            else:
                raise ValueError("Checkpoint game gap or unfinished predecessor")
            if index < 368 or index >= 5000 or seq != expected_seq:
                raise ValueError("Invalid checkpoint sequence")
            if state["id"] != f"{index//5}/{index%5}":
                raise ValueError("Invalid checkpoint game ID")
            last_index, last_seq, last = index, seq, state
        weights = [load_checkpoint(plan["models"][str(i)]["path"])[0] for i in range(5)]
        verify_pending(plan, weights[3])
        hashes = [hashlib.sha256(w.tobytes()).hexdigest() for w in weights]
        prev = 182.235
        if last is not None:
            prev = max(prev, last["elapsed"] + max(0.0, time.time()-last["_wall"]))
        proc = psutil.Process()
        n = last_index if last is not None and "_event" not in last else last_index + 1
        while n < 5000:
            j, i = divmod(n, 5)
            seed = plan["seed_start"]+j
            chance, ties = streams(seed)
            if n == last_index and last is not None:
                seq, state = last_seq + 1, last
            else:
                seq = 0
                if n == 368:
                    state = json.loads((OLD / "checkpoint.tmp").read_text())
                else:
                    state = {"id": f"{j}/{i}", "model": i, "seed": seed,
                        "board": initial(chance).tolist(), "score": 0, "paid": False,
                        "actions": [], "ranks": [], "empty": [], "scores": [], "high": [],
                        "nodes": 0, "inference_seconds": 0.0, "over": False}
                if state["id"] != f"{j}/{i}" or state["seed"] != seed:
                    raise ValueError("Pending checkpoint does not match next game")
                state["model_sha256"] = plan["models"][str(i)]["sha256"]
                state["elapsed"] = prev + time.monotonic()-started
                state["_wall"] = time.time()
                st.save(n, seq, state)
                seq += 1
            while "_event" not in state:
                elapsed = prev + time.monotonic()-started
                if elapsed >= plan["limits"]["seconds"]-10:
                    print("Budget exhausted; committed checkpoint retained", flush=True)
                    return
                if proc.memory_info().rss > plan["limits"]["rss_bytes"]:
                    raise RuntimeError("RSS limit; committed checkpoint retained")
                state = persist_segment(st, n, seq, state, weights[i], chance, ties,
                                        elapsed, proc.memory_info().rss)
                seq += 1
            if hashlib.sha256(weights[i].tobytes()).hexdigest() != hashes[i]:
                raise ValueError("Frozen weights changed")
            n += 1
            if n % 100 == 0:
                audit(plan)
                size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                if size > 2000000000:
                    raise RuntimeError("Output budget; committed records retained")
                print(f"games={n}/5000 elapsed={state['elapsed']:.1f}s bytes={size}", flush=True)
        audit(plan)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
