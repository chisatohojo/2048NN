"""Preregistered Phase 6.7 distribution diagnosis and bounded DAgger study."""

import hashlib
import json
import os
import subprocess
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
from learning_2048_phase66.kernel import student_game  # noqa: E402
from learning_2048_phase66.student import load_model  # noqa: E402
from learning_2048_phase67.analysis import summarize, train_round  # noqa: E402
from learning_2048_phase67.kernel import label_saved, trace_game  # noqa: E402

ROOT = Path("runs/phase67-main")
PLAN = Path("configs/phase67-preregistration.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def randoms(seed, cap):
    return (
        np.random.default_rng(seed).random((cap + 2, 2)),
        np.random.default_rng(seed + 2**40).random(cap),
    )


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def verify_prereg(plan):
    if subprocess.check_output(["git", "status", "--porcelain=v1"], text=True).strip():
        raise ValueError("Working tree must be clean")
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(PLAN)], text=True
    ).strip()
    if (
        not commit
        or json.loads(subprocess.check_output(["git", "show", f"{commit}:{PLAN.as_posix()}"]))
        != plan
    ):
        raise ValueError("Uncommitted preregistration")
    for path, digest in plan["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Source hash mismatch: {path}")
    for category in ("teachers", "students", "untrained", "phase66_checkpoints"):
        for v in plan[category].values():
            if sha(v["path"]) != v["sha256"]:
                raise ValueError(f"Input hash mismatch: {category}")
    lim = plan["limits"]
    if (
        lim["threads"] != 1
        or lim["rss_bytes"] > 1073741824
        or lim["wall_seconds"] > 7200
        or lim["output_bytes"] > 2147483648
    ):
        raise ValueError("Unsafe limits")
    if (
        plan["evaluation"]["games_per_model"] != 200
        or plan["dagger"]["games_per_model_round"] != 20
        or plan["dagger"]["rounds"] != 2
    ):
        raise ValueError("Changed experimental budget")
    return commit


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = json.loads(PLAN.read_text(encoding="utf-8"))
    registered = verify_prereg(p)
    audit = json.loads(Path("artifacts/phase67/audit.json").read_text(encoding="utf-8"))
    if (
        audit["final_accuracy"] < 0.99
        or audit["torch_numba_argmax_mismatches"] != 0
        or not audit["teacher_labels_and_afterstates_match"]
    ):
        raise ValueError("Audit failed; DAgger prohibited")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        manifest = {"plan_sha256": sha(PLAN), "registration_commit": registered}
        mp = ROOT / "manifest.json"
        if mp.exists():
            if json.loads(mp.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Manifest differs")
        else:
            with mp.open("x", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        journal = ROOT / "events.jsonl"
        old = (
            [json.loads(s) for s in journal.read_text(encoding="utf-8").splitlines()]
            if journal.exists()
            else []
        )
        events = {r["id"]: r for r in old}
        if len(events) != len(old):
            raise ValueError("Duplicate event")
        reserve = ROOT / "unfinished.json"
        if reserve.exists():
            raise RuntimeError("Unresolved reservation preserved; inspect before resuming")
        previous = max((r["elapsed"] for r in old), default=0.0)
        proc = psutil.Process()
        peak = proc.memory_info().rss
        disk_check = -1

        def guard():
            nonlocal peak, disk_check
            peak = max(peak, proc.memory_info().rss)
            elapsed = previous + time.monotonic() - START
            if peak > p["limits"]["rss_bytes"] or elapsed > p["limits"]["wall_seconds"]:
                raise RuntimeError("Resource limit reached")
            if len(events) // 25 != disk_check:
                disk_check = len(events) // 25
                size = sum(x.stat().st_size for x in ROOT.rglob("*") if x.is_file())
                if size > p["limits"]["output_bytes"] - 30000000:
                    raise RuntimeError("Disk limit reached")

        def begin(key):
            guard()
            with reserve.open("x", encoding="utf-8") as f:
                json.dump({"id": key, "attempt": uuid.uuid4().hex}, f)

        def finish(key, row):
            record = {
                "id": key,
                "elapsed": previous + time.monotonic() - START,
                "rss_bytes": proc.memory_info().rss,
                **row,
            }
            append(journal, record)
            events[key] = record
            reserve.unlink()

        def save_trace(path, r, meta):
            with path.open("xb") as f:
                np.savez_compressed(
                    f,
                    boards=r[0],
                    paid=r[1],
                    mask=r[2],
                    teacher_values=r[3],
                    actions=r[4],
                    student_actions=r[5],
                    metadata=np.asarray(json.dumps(meta, sort_keys=True)),
                )

        teachers = []
        teacher_hash = []
        params = {"C": [], "U": []}
        for i in range(5):
            w, info = load_checkpoint(p["teachers"][str(i)]["path"])
            if info["model_index"] != i or not np.isfinite(w).all():
                raise ValueError("Invalid teacher")
            teachers.append(w)
            teacher_hash.append(hashlib.sha256(w.tobytes()).hexdigest())
            for c in "CU":
                a, _ = load_model(p["students" if c == "C" else "untrained"][str(i)]["path"])
                params[c].append(a)
        # Verify every original Phase 6.6 teacher dataset file before reading it.
        if sha('runs/phase66-main/events.jsonl') != p['phase66_journal_sha256']:
            raise ValueError('Phase 6.6 journal changed')
        oldevents = [
            json.loads(x)
            for x in Path("runs/phase66-main/events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        data = [r for r in oldevents if r["phase"] == "data"]
        if len(data) != 500:
            raise ValueError("Missing teacher data")
        for r in data:
            if sha(r["path"]) != r["sha256"]:
                raise ValueError("Teacher trace changed")
        combined = hashlib.sha256(
            "".join(r["id"] + r["sha256"] for r in sorted(data, key=lambda r: r["id"])).encode()
        ).hexdigest()
        if combined != p["phase66_data_manifest_sha256"]:
            raise ValueError("Teacher data ledger changed")
        # Original validation games, not Phase 6.6 evaluation games.
        for i in range(5):
            for j in range(20):
                event = next(r for r in data if r["id"] == f"data/{i}/validation/{j}")
                with np.load(event["path"], allow_pickle=False) as f:
                    boards = f["boards"].copy()
                    paid = f["paid"].copy()
                    masks = f["mask"].copy()
                    tq = f["teacher_values"].copy()
                    ta = f["actions"].copy()
                    trace_meta = json.loads(str(f["metadata"]))
                ties = np.random.default_rng(event["seed"] + 2**40).random(4000)[: len(boards)]
                for c in "UC":
                    key = f"teacher-validation/{i}/{j}/{c}"
                    if key in events:
                        continue
                    begin(key)
                    chosen = label_saved(boards, paid, masks, tq, ta, ties, params[c][i])
                    summary = summarize(boards, masks, tq, ta, chosen)
                    finish(
                        key,
                        {
                            "phase": "teacher-validation",
                            "model": i,
                            "condition": c,
                            "game": j,
                            "game_over": trace_meta["game_over"],
                            "truncated": trace_meta["truncated"],
                            "summary": summary,
                        },
                    )
            print(f"teacher validation model={i} complete", flush=True)
        # New independent diagnostic trajectories before any DAgger update.
        for i in range(5):
            for j in range(p["diagnostics"]["games_per_model"]):
                seed = p["diagnostics"]["seed_start"] + i * 1000000 + j
                for c in "UC":
                    key = f"diagnostic/{i}/{j}/{c}"
                    folder = ROOT / "diagnostics" / f"model-{i}"
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"{c}-{j:02}.npz"
                    if key in events:
                        if sha(path) != events[key]["sha256"]:
                            raise ValueError("Diagnostic trace changed")
                        continue
                    begin(key)
                    chance, ties = randoms(seed, 4000)
                    r = trace_game(teachers[i], params[c][i], 2, chance, ties)
                    meta = {
                        "seed": seed,
                        "model": i,
                        "condition": c,
                        "score": int(r[6]),
                        "steps": int(r[8]),
                        "game_over": bool(r[9]),
                        "truncated": bool(r[10]),
                    }
                    save_trace(path, r, meta)
                    finish(
                        key,
                        {
                            "phase": "diagnostic",
                            "seed": seed,
                            "model": i,
                            "condition": c,
                            "sha256": sha(path),
                            "path": str(path),
                            "score": int(r[6]),
                            "max_tile": 1 << int(r[7]),
                            "steps": int(r[8]),
                            "game_over": bool(r[9]),
                            "truncated": bool(r[10]),
                            "summary": summarize(r[0], r[2], r[3], r[4], r[5]),
                        },
                    )
            print(f"own-state diagnosis model={i} complete", flush=True)
        trained = []
        # Each model receives two fixed rounds; each new game follows the student trajectory.
        for i in range(5):
            initial = p["phase66_checkpoints"][str(i)]["path"]
            old_paths = [r["path"] for r in data if r["model"] == i and r["split"] == "train"]
            old_paths.sort()
            new_paths = []
            current = params["C"][i]
            for round_index in (1, 2):
                for j in range(p["dagger"]["games_per_model_round"]):
                    seed = p["dagger"]["seed_start"][str(round_index)] + i * 1000000 + j
                    key = f"dagger-data/{i}/{round_index}/{j}"
                    folder = ROOT / "dagger-data" / f"model-{i}" / f"round-{round_index}"
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"game-{j:02}.npz"
                    new_paths.append(path)
                    if key in events:
                        if sha(path) != events[key]["sha256"]:
                            raise ValueError("DAgger trace changed")
                        continue
                    begin(key)
                    chance, ties = randoms(seed, 4000)
                    r = trace_game(teachers[i], current, 2, chance, ties)
                    meta = {
                        "seed": seed,
                        "model": i,
                        "round": round_index,
                        "teacher_sha256": p["teachers"][str(i)]["sha256"],
                        "behavior": "student without intervention",
                        "steps": int(r[8]),
                    }
                    save_trace(path, r, meta)
                    finish(
                        key,
                        {
                            "phase": "dagger-data",
                            "model": i,
                            "round": round_index,
                            "seed": seed,
                            "path": str(path),
                            "sha256": sha(path),
                            "steps": int(r[8]),
                            "score": int(r[6]),
                            "summary": summarize(r[0], r[2], r[3], r[4], r[5]),
                        },
                    )
                key = f"dagger-train/{i}/{round_index}"
                folder = ROOT / "students" / f"model-{i}" / f"round-{round_index}"
                final = folder / "student.npz"
                meta = {
                    "schema": "phase67-dagger-v1",
                    "model_index": i,
                    "round": round_index,
                    "plan_sha256": sha(PLAN),
                    "teacher_sha256": p["teachers"][str(i)]["sha256"],
                    "start_checkpoint_sha256": sha(initial),
                    "new_data_sha256": hashlib.sha256(
                        "".join(sha(x) for x in new_paths).encode()
                    ).hexdigest(),
                }
                if key not in events:
                    begin(key)
                    tick = time.perf_counter()
                    digest, history = train_round(
                        old_paths,
                        new_paths,
                        initial,
                        folder,
                        seed=p["dagger"]["sampling_seed_start"] + i * 10 + round_index,
                        metadata=meta,
                        guard=guard,
                    )
                    finish(
                        key,
                        {
                            "phase": "dagger-train",
                            "model": i,
                            "round": round_index,
                            "path": str(final),
                            "sha256": digest,
                            "history": history,
                            "new_games": len(new_paths),
                            "seconds": time.perf_counter() - tick,
                        },
                    )
                if not final.exists() or sha(final) != events[key]["sha256"]:
                    raise ValueError("Student checkpoint mismatch")
                current, got = load_model(final)
                if got != meta:
                    raise ValueError("Student metadata mismatch")
                initial = folder / "epoch-02.pt"
                print(
                    f"dagger model={i} round={round_index} games={len(new_paths)} "
                    f"elapsed={previous + time.monotonic() - START:.1f}s",
                    flush=True,
                )
            trained.append(current)
        params["D"] = trained
        # Paired seed/model; teacher Q evaluated on every visited state.
        for j in range(p["evaluation"]["games_per_model"]):
            seed = p["evaluation"]["seed_start"] + j
            for i in range(5):
                for c in ("A", "B", "C", "D", "U"):
                    key = f"evaluation/{j}/{i}/{c}"
                    if key in events:
                        continue
                    begin(key)
                    chance, ties = randoms(seed, 4000)
                    tick = time.perf_counter()
                    reference = (
                        play(teachers[i], chance, ties, 0, 1 if c == "A" else 2)
                        if c in "AB"
                        else student_game(teachers[i], params[c][i], chance, ties, False)
                    )
                    inference_seconds = time.perf_counter() - tick
                    r = trace_game(
                        teachers[i],
                        params["C"][i] if c in "AB" else params[c][i],
                        0 if c == "A" else 1 if c == "B" else 2,
                        chance,
                        ties,
                    )
                    refactions = reference[10] if c in "AB" else reference[9]
                    if not np.array_equal(r[5], refactions) or r[6] != reference[0]:
                        raise ValueError("Trajectory diverged")
                    if hashlib.sha256(teachers[i].tobytes()).hexdigest() != teacher_hash[i]:
                        raise ValueError("Teacher mutated")
                    finish(
                        key,
                        {
                            "phase": "evaluation",
                            "seed": seed,
                            "model": i,
                            "condition": c,
                            "score": int(r[6]),
                            "max_tile": 1 << int(r[7]),
                            "steps": int(r[8]),
                            "game_over": bool(r[9]),
                            "truncated": bool(r[10]),
                            "first2048": int(r[11]),
                            "first4096": int(r[12]),
                            "first8192": int(r[13]),
                            "inference_seconds": inference_seconds,
                            "summary": summarize(r[0], r[2], r[3], r[4], r[5]),
                        },
                    )
            if (j + 1) % 10 == 0:
                print(
                    f"evaluation seed={j + 1}/{p['evaluation']['games_per_model']} "
                    f"elapsed={previous + time.monotonic() - START:.1f}s "
                    f"rss={peak / 1048576:.1f}MiB",
                    flush=True,
                )
        for group in ("teachers", "students", "untrained", "phase66_checkpoints"):
            for v in p[group].values():
                if sha(v["path"]) != v["sha256"]:
                    raise ValueError("Source changed")
        print(
            f"Complete: events={len(events)} elapsed={previous + time.monotonic() - START:.1f}s "
            f"peak_rss={peak / 1048576:.1f}MiB",
            flush=True,
        )
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
