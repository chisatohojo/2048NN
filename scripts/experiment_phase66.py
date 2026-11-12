"""Fixed-budget teacher collection, supervised students and independent evaluation."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

START = time.monotonic()
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play  # noqa: E402
from learning_2048_phase66.kernel import collect_teacher, student_game  # noqa: E402
from learning_2048_phase66.student import load_dataset, load_model, save_model, train  # noqa: E402

ROOT = Path("runs/phase66-main")
PLAN = Path("configs/phase66-plan.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_row(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def randoms(seed, cap):
    return (
        np.random.default_rng(seed).random((cap + 2, 2)),
        np.random.default_rng(seed + 2**40).random(cap),
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = json.loads(PLAN.read_text(encoding="utf-8"))
    limits = p["resource_limits"]
    if (
        limits["cpu_threads"] != 1
        or limits["rss_bytes"] > 1073741824
        or limits["wall_seconds"] > 7200
        or limits["output_bytes"] > 2147483648
        or p["evaluation"]["games_per_model"] != 1000
        or p["data"]["train_games_per_model"] != 80
        or p["data"]["validation_games_per_model"] != 20
        or p["diagnostic"]["games_per_model"] != 100
        or p["diagnostic"]["max_steps"] != 8000
    ):
        raise ValueError("Invalid fixed plan or safety limits")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        manifest = {"plan_sha256": sha(PLAN), "teachers": p["teachers"]}
        manifest_path = ROOT / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Plan changed")
        else:
            with manifest_path.open("x", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        for v in p["teachers"].values():
            if sha(v["path"]) != v["sha256"]:
                raise ValueError("Teacher changed")
        journal = ROOT / "events.jsonl"
        old = (
            [json.loads(s) for s in journal.read_text(encoding="utf-8").splitlines()]
            if journal.exists()
            else []
        )
        events = {r["id"]: r for r in old}
        if len(events) != len(old):
            raise ValueError("Duplicate journal event")
        previous = max((r["elapsed"] for r in old), default=0.0)
        proc = psutil.Process()
        peak = proc.memory_info().rss
        reserve = ROOT / "unfinished.json"
        if reserve.exists():
            raise RuntimeError("Unfinished reservation preserved; inspect before resume")
        last_disk_check = -1

        def guard():
            nonlocal peak, last_disk_check
            peak = max(peak, proc.memory_info().rss)
            elapsed = previous + time.monotonic() - START
            if peak > limits["rss_bytes"] or elapsed > limits["wall_seconds"]:
                raise RuntimeError(f"Safety stop: RSS/time {peak} {elapsed:.1f}")
            if len(events) // 25 != last_disk_check:
                last_disk_check = len(events) // 25
                size = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
                if size > limits["output_bytes"] - 30000000:
                    raise RuntimeError("Safety stop: disk")

        def begin(key):
            guard()
            with reserve.open("x", encoding="utf-8") as f:
                json.dump({"id": key, "attempt": uuid.uuid4().hex}, f)

        def finish(key, fields):
            row = {
                "id": key,
                "elapsed": previous + time.monotonic() - START,
                "rss_bytes": proc.memory_info().rss,
                **fields,
            }
            write_row(journal, row)
            events[key] = row
            reserve.unlink()

        teachers = []
        teacher_hash = []
        for i in range(5):
            w, info = load_checkpoint(p["teachers"][str(i)]["path"])
            if info["model_index"] != i or info["condition"] != "A" or not np.isfinite(w).all():
                raise ValueError("Invalid teacher")
            teachers.append(w)
            teacher_hash.append(hashlib.sha256(w.tobytes()).hexdigest())
        students = []
        for i in range(5):
            paths = {"train": [], "validation": []}
            for split in ("train", "validation"):
                count = p["data"][f"{split}_games_per_model"]
                start = p["data"][f"{split}_start"] + i * p["data"]["model_seed_stride"]
                folder = ROOT / "teacher-data" / f"model-{i}" / split
                folder.mkdir(parents=True, exist_ok=True)
                for j in range(count):
                    seed = start + j
                    key = f"data/{i}/{split}/{j}"
                    path = folder / f"game-{j:04d}.npz"
                    paths[split].append(path)
                    if key in events:
                        if not path.exists() or sha(path) != events[key]["sha256"]:
                            raise ValueError("Saved teacher trace changed")
                        continue
                    begin(key)
                    cap = 4000
                    chance, ties = randoms(seed, cap)
                    tick = time.perf_counter()
                    r = collect_teacher(teachers[i], chance, ties)
                    if hashlib.sha256(teachers[i].tobytes()).hexdigest() != teacher_hash[i]:
                        raise ValueError("Teacher modified")
                    n = int(r[10])
                    done = np.zeros(n, np.bool_)
                    cut = np.zeros(n, np.bool_)
                    done[-1] = r[11]
                    cut[-1] = r[12]
                    history = np.stack(
                        (r[6], np.max(r[0], axis=1) >= 12, np.max(r[0], axis=1) >= 13), axis=1
                    )
                    metadata = {
                        "seed": seed,
                        "model": i,
                        "teacher_sha256": p["teachers"][str(i)]["sha256"],
                        "teacher_depth": 2,
                        "goal": None,
                        "max_steps": cap,
                        "score": int(r[8]),
                        "steps": n,
                        "game_over": bool(r[11]),
                        "truncated": bool(r[12]),
                        "first2048": int(r[13]),
                        "first4096": int(r[14]),
                        "first8192": int(r[15]),
                        "split": split,
                        "invalid_q_encoding": "0, use legal mask",
                    }
                    with path.open("xb") as f:
                        np.savez_compressed(
                            f,
                            boards=r[0],
                            afterstates=r[1],
                            mask=r[2],
                            merge=r[3],
                            bonus=r[4],
                            teacher_values=r[5],
                            paid=r[6],
                            actions=r[7],
                            moves=np.arange(1, n + 1, dtype=np.int32),
                            max_tiles=np.left_shift(1, np.max(r[0], axis=1).astype(np.int64)),
                            achieved=history,
                            terminated=done,
                            truncated=cut,
                            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                        )
                    ranks = np.max(r[0], axis=1)
                    finish(
                        key,
                        {
                            "phase": "data",
                            "model": i,
                            "split": split,
                            "seed": seed,
                            "path": str(path),
                            "sha256": sha(path),
                            "steps": n,
                            "score": int(r[8]),
                            "board2048": int(np.sum(ranks >= 11)),
                            "board4096": int(np.sum(ranks >= 12)),
                            "board8192": int(np.sum(ranks >= 13)),
                            "seconds": time.perf_counter() - tick,
                            "bytes": path.stat().st_size,
                        },
                    )
                    if (j + 1) % 20 == 0:
                        print(
                            f"data model={i} {split} {j + 1}/{count} "
                            f"elapsed={events[key]['elapsed']:.1f}s",
                            flush=True,
                        )
            key = f"student/{i}"
            folder = ROOT / "students" / f"model-{i}"
            folder.mkdir(parents=True, exist_ok=True)
            final = folder / "student.npz"
            data_hash = hashlib.sha256(
                "".join(sha(x) for x in paths["train"] + paths["validation"]).encode()
            ).hexdigest()
            meta = {
                "schema": "phase66-student-v1",
                "model_index": i,
                "teacher_sha256": p["teachers"][str(i)]["sha256"],
                "data_sha256": data_hash,
                "plan_sha256": sha(PLAN),
            }
            if key not in events:
                begin(key)
                tick = time.perf_counter()
                data = load_dataset(paths["train"])
                validation = load_dataset(paths["validation"])
                model, history = train(
                    data,
                    validation,
                    seed=p["student"]["model_seed_start"] + i,
                    epochs=p["student"]["epochs"],
                    batch_size=p["student"]["batch_size"],
                    lr=p["student"]["learning_rate"],
                    directory=folder / "checkpoints",
                    metadata=meta,
                    guard=guard,
                )
                digest = save_model(final, model, meta)
                del data, validation, model
                finish(
                    key,
                    {
                        "phase": "student",
                        "model": i,
                        "path": str(final),
                        "sha256": digest,
                        "history": history,
                        "seconds": time.perf_counter() - tick,
                        "bytes": final.stat().st_size,
                        "data_sha256": data_hash,
                    },
                )
                print(
                    f"student model={i} accuracy={history[-1]['validation_accuracy']:.3f} "
                    f"elapsed={events[key]['elapsed']:.1f}s",
                    flush=True,
                )
            if not final.exists() or sha(final) != events[key]["sha256"]:
                raise ValueError("Student checkpoint changed")
            params, got = load_model(final)
            if got != meta:
                raise ValueError("Student metadata mismatch")
            students.append(params)
        for j in range(p["evaluation"]["games_per_model"]):
            seed = p["evaluation"]["seed_start"] + j
            for i in range(5):
                for condition in ("A", "B", "C"):
                    key = f"eval/{j}/{i}/{condition}"
                    if key in events:
                        continue
                    begin(key)
                    cap = p["evaluation"]["max_steps"]
                    chance, ties = randoms(seed, cap)
                    tick = time.perf_counter()
                    if condition in ("A", "B"):
                        r = play(teachers[i], chance, ties, 0, 1 if condition == "A" else 2)
                        elapsed = time.perf_counter() - tick
                        score, rank, steps, over, cut, f2048, f4096, f8192 = (
                            int(r[0]),
                            int(r[1]),
                            int(r[2]),
                            bool(r[4]),
                            bool(r[5]),
                            int(r[6]),
                            int(r[7]),
                            int(r[8]),
                        )
                        agree = 0
                        nodes = int(r[9])
                        agreement_seconds = 0.0
                    else:
                        r = student_game(teachers[i], students[i], chance, ties, False)
                        elapsed = time.perf_counter() - tick
                        ag = time.perf_counter()
                        replay = student_game(teachers[i], students[i], chance, ties, True)
                        agreement_seconds = time.perf_counter() - ag
                        if r[:8] != replay[:8] or not np.array_equal(r[9], replay[9]):
                            raise ValueError("Student replay diverged")
                        score, rank, steps, over, cut, f2048, f4096, f8192 = (
                            int(r[0]),
                            int(r[1]),
                            int(r[2]),
                            bool(r[3]),
                            bool(r[4]),
                            int(r[5]),
                            int(r[6]),
                            int(r[7]),
                        )
                        agree = int(replay[8])
                        nodes = 0
                    if hashlib.sha256(teachers[i].tobytes()).hexdigest() != teacher_hash[i]:
                        raise ValueError("Teacher modified")
                    finish(
                        key,
                        {
                            "phase": "evaluation",
                            "seed": seed,
                            "model": i,
                            "condition": condition,
                            "score": score,
                            "max_tile": 1 << rank,
                            "steps": steps,
                            "game_over": over,
                            "truncated": cut,
                            "first2048": f2048,
                            "first4096": f4096,
                            "first8192": f8192,
                            "agreement_steps": agree,
                            "invalid_actions": 0,
                            "nodes": nodes,
                            "seconds": elapsed,
                            "agreement_seconds": agreement_seconds,
                        },
                    )
            if (j + 1) % 25 == 0:
                print(
                    f"evaluation seeds={j + 1}/{p['evaluation']['games_per_model']} "
                    f"elapsed={previous + time.monotonic() - START:.1f}s "
                    f"rss={peak / 1048576:.1f}MiB",
                    flush=True,
                )
        for j in range(p["diagnostic"]["games_per_model"]):
            seed = p["diagnostic"]["seed_start"] + j
            for i in range(5):
                key = f"diagnostic/{j}/{i}"
                if key in events:
                    continue
                begin(key)
                cap = p["diagnostic"]["max_steps"]
                chance, ties = randoms(seed, cap)
                tick = time.perf_counter()
                r = collect_teacher(teachers[i], chance, ties)
                if hashlib.sha256(teachers[i].tobytes()).hexdigest() != teacher_hash[i]:
                    raise ValueError("Teacher modified")
                finish(
                    key,
                    {
                        "phase": "diagnostic",
                        "seed": seed,
                        "model": i,
                        "score": int(r[8]),
                        "max_tile": 1 << int(r[9]),
                        "steps": int(r[10]),
                        "game_over": bool(r[11]),
                        "truncated": bool(r[12]),
                        "first2048": int(r[13]),
                        "first4096": int(r[14]),
                        "first8192": int(r[15]),
                        "empty_after8192": int(r[16]),
                        "survival_after8192": int(r[10] - r[15]) if r[15] > 0 else None,
                        "nodes": int(r[17]),
                        "seconds": time.perf_counter() - tick,
                    },
                )
            if (j + 1) % 20 == 0:
                print(
                    f"diagnostic seeds={j + 1}/{p['diagnostic']['games_per_model']} "
                    f"elapsed={previous + time.monotonic() - START:.1f}s",
                    flush=True,
                )
        for v in p["teachers"].values():
            if sha(v["path"]) != v["sha256"]:
                raise ValueError("Source changed")
        print(
            f"Complete: events={len(events)} elapsed={previous + time.monotonic() - START:.1f}s "
            f"peak={peak / 1048576:.1f}MiB",
            flush=True,
        )
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
