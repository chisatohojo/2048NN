"""Preregistered matched-data bounded-residual study with resumable records."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase14.kernel import choose  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play as original_play  # noqa: E402
from learning_2048_phase66.student import load_model, save_model  # noqa: E402
from learning_2048_phase67.analysis import summarize  # noqa: E402
from learning_2048_phase67.kernel import trace_game  # noqa: E402
from learning_2048_phase68.kernel import labels  # noqa: E402
from learning_2048_phase610.kernel import play, values  # noqa: E402
from scripts.experiment_phase68 import make_model  # noqa: E402

ROOT = Path("runs/phase610-main")
PLAN = Path("configs/phase610-plan.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def randoms(seed):
    return np.random.default_rng(seed).random((4002, 2)), np.random.default_rng(
        seed + 2**40
    ).random(4000)


def read_data(path):
    with np.load(path, allow_pickle=False) as f:
        return {
            k: f[k].copy() for k in ("boards", "paid", "base", "teacher", "mask", "actions", "ties")
        }


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def history(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    out = {x["id"]: x for x in rows}
    if len(rows) != len(out):
        raise ValueError("Duplicate event")
    return out


def guard(start, prior):
    if time.monotonic() - start + prior > 6900 or psutil.Process().memory_info().rss > 1073741824:
        raise RuntimeError("Time or RSS safety limit")
    if sum(x.stat().st_size for x in ROOT.rglob("*") if x.is_file()) > 2100000000:
        raise RuntimeError("Output safety limit")


def freeze_inputs(plan):
    for path, digest in plan["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Registered source differs: {path}")
    for record in plan["teachers"].values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Teacher differs")


@njit(cache=True)
def diagnostic(weights, boards, paid, mask, base, ties, aparams, bparams):
    n = len(boards)
    a = np.empty(n, np.int8)
    b = np.empty(n, np.int8)
    b_unbounded = np.empty(n, np.int8)
    original = np.empty(n, np.int8)
    da = np.zeros((n, 4), np.float64)
    db = np.zeros((n, 4), np.float64)
    for j in range(n):
        qa, ma, da[j] = values(weights, boards[j], paid[j], aparams, False)
        qb, mb, db[j] = values(weights, boards[j], paid[j], bparams, True)
        qraw, _, _ = values(weights, boards[j], paid[j], bparams, False)
        if not np.all(ma == mask[j]) or not np.all(mb == mask[j]):
            raise ValueError("Invalid mask")
        q0 = np.full(4, -np.inf)
        for k in range(4):
            if mask[j, k]:
                q0[k] = base[j, k]
        original[j] = choose(q0, mask[j], ties[j])
        a[j] = choose(qa, mask[j], ties[j])
        b[j] = choose(qb, mask[j], ties[j])
        b_unbounded[j] = choose(qraw, mask[j], ties[j])
    return original, a, b, b_unbounded, da, db


def collect(plan, start):
    journal = ROOT / "collection.jsonl"
    events = history(journal)
    prior = max((r["elapsed"] for r in events.values()), default=0.0)
    params = tuple(
        np.zeros(shape, np.float32) for shape in ((64, 21), (64,), (32, 64), (32,), (4, 32), (4,))
    )
    for i in range(5):
        w, _ = load_checkpoint(plan["teachers"][str(i)]["path"])
        sources = {"train": {"teacher": [], "one": []}, "validation": {"teacher": [], "one": []}}
        for split in ("train", "validation"):
            for policy in ("teacher", "one"):
                for j in range(20 if split == "train" else 5):
                    guard(start, prior)
                    key = f"game/{i}/{split}/{policy}/{j}"
                    path = ROOT / f"game-{i}-{split}-{policy}-{j:02}.npz"
                    sources[split][policy].append(path)
                    if key in events:
                        if sha(path) != events[key]["sha256"]:
                            raise ValueError("Saved game mismatch")
                        continue
                    if path.exists():
                        raise RuntimeError("Unrecorded partial game; preserve and inspect")
                    seed = plan["seeds"][f"{split}_{policy}"] + i * 1000 + j
                    chance, ties = randoms(seed)
                    r = (
                        trace_game(w, params, 1, chance, ties)
                        if policy == "teacher"
                        else play(w, params, chance, ties, 2)
                    )
                    boards, paid = (r[0], r[1]) if policy == "teacher" else (r[4], r[5])
                    with path.open("xb") as f:
                        np.savez_compressed(f, boards=boards, paid=paid, seed=seed)
                    record = {
                        "id": key,
                        "path": str(path),
                        "sha256": sha(path),
                        "seed": seed,
                        "steps": len(boards),
                        "elapsed": prior + time.monotonic() - start,
                    }
                    append(journal, record)
                    events[key] = record
        for split in ("train", "validation"):
            key = f"data/{i}/{split}"
            path = ROOT / f"data-{i}-{split}.npz"
            if key in events:
                if sha(path) != events[key]["sha256"]:
                    raise ValueError("Dataset mismatch")
                continue
            if path.exists():
                raise RuntimeError("Unrecorded partial dataset; preserve and inspect")
            rng = np.random.default_rng(
                plan["seeds"]["sampling"] + i * 10 + (split == "validation")
            )
            sampled = []
            for policy in ("teacher", "one"):
                boards, paid = [], []
                for fpath in sources[split][policy]:
                    with np.load(fpath, allow_pickle=False) as f:
                        boards.append(f["boards"].copy())
                        paid.append(f["paid"].copy())
                board, achieved = np.concatenate(boards), np.concatenate(paid)
                count = 10000 if split == "train" else 1000
                ids = rng.choice(len(board), count, replace=False)
                sampled.append((board[ids], achieved[ids]))
            board = np.concatenate([x[0] for x in sampled])
            paid = np.concatenate([x[1] for x in sampled])
            ties = rng.random(len(board))
            base, teacher, mask, actions = labels(w, board, paid, ties)
            with path.open("xb") as f:
                np.savez_compressed(
                    f,
                    boards=board,
                    paid=paid,
                    base=base,
                    teacher=teacher,
                    mask=mask,
                    actions=actions,
                    ties=ties,
                )
            record = {
                "id": key,
                "path": str(path),
                "sha256": sha(path),
                "states": len(board),
                "elapsed": prior + time.monotonic() - start,
            }
            append(journal, record)
            events[key] = record
        print(f"collected model={i} elapsed={prior + time.monotonic() - start:.1f}s", flush=True)
    manifest = {
        "events_sha256": sha(journal),
        "datasets": [events[f"data/{i}/{s}"] for i in range(5) for s in ("train", "validation")],
        "games": 250,
        "elapsed": prior + time.monotonic() - start,
    }
    target = ROOT / "data-manifest.json"
    if target.exists():
        raise ValueError("Manifest already exists; inspect before restart")
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def train_one(dataset, i, condition, start, prior):
    d = read_data(dataset["path"])
    board, paid, legal = (torch.from_numpy(d[k]) for k in ("boards", "paid", "mask"))
    base = torch.from_numpy((d["base"] / 1024).astype(np.float32))
    target = torch.from_numpy(d["actions"].astype(np.int64))
    model = make_model(610000 + i)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(610100 + i)
    folder = ROOT / f"models/{i}/{condition}"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": i,
        "condition": condition,
        "dataset_sha256": dataset["sha256"],
        "bound": 100 if condition == "B" else None,
    }
    checkpoints = sorted(folder.glob("epoch-*.pt"))
    logs, first = [], 0
    if checkpoints:
        cp = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        if cp["metadata"] != metadata:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        generator.set_state(cp["generator"])
        logs, first = cp["history"], cp["epoch"]
    for epoch in range(first, 4):
        guard(start, prior)
        order = torch.randperm(len(board), generator=generator)
        total, count = 0.0, 0
        for offset in range(0, len(order), 512):
            ids = order[offset : offset + 512]
            x = torch.cat(
                (
                    board[ids].clamp(0, 15).float() / 15,
                    paid[ids].float().reshape(-1, 1),
                    legal[ids].float(),
                ),
                dim=1,
            )
            raw = model.layers(x)
            correction = (
                (100.0 / 1024.0) * torch.tanh(raw * (1024.0 / 100.0)) if condition == "B" else raw
            )
            logits = (base[ids] + correction).masked_fill(~legal[ids], -1e9)
            loss = (
                torch.nn.functional.cross_entropy(logits, target[ids])
                + 0.001 * correction[legal[ids]].square().mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            count += 1
        logs.append({"epoch": epoch + 1, "loss": total / len(board), "updates": count})
        state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "generator": generator.get_state(),
            "history": logs,
            "metadata": metadata,
            "elapsed": prior + time.monotonic() - start,
        }
        with (folder / f"epoch-{epoch + 1:02}.pt").open("xb") as f:
            torch.save(state, f)
    final = folder / "student.npz"
    if not final.exists():
        save_model(final, model, metadata)
    params, got = load_model(final)
    if got != metadata or any(not np.isfinite(p).all() for p in params):
        raise ValueError("Model mismatch")
    for j, layer in enumerate((0, 2, 4)):
        if not np.array_equal(
            params[j * 2], model.layers[layer].weight.detach().numpy()
        ) or not np.array_equal(params[j * 2 + 1], model.layers[layer].bias.detach().numpy()):
            raise ValueError("Final model differs from checkpoint")
    return {"path": str(final), "sha256": sha(final), "metadata": metadata, "history": logs}


def train(data, start):
    prior = data["elapsed"]
    for path in ROOT.glob("models/*/*/epoch-*.pt"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        prior = max(prior, checkpoint["elapsed"])
    datasets = {(int(r["id"].split("/")[1]), r["id"].split("/")[2]): r for r in data["datasets"]}
    for record in datasets.values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Data changed")
    models = {}
    for i in range(5):
        for c in "AB":
            models[f"{i}/{c}"] = train_one(datasets[(i, "train")], i, c, start, prior)
            print(f"trained {i}/{c} elapsed={prior + time.monotonic() - start:.1f}s", flush=True)
    manifest = ROOT / "model-manifest.json"
    if manifest.exists():
        raise ValueError("Manifest exists")
    manifest.write_text(
        json.dumps({"models": models, "elapsed": prior + time.monotonic() - start}, indent=2) + "\n"
    )


def evaluate(plan, data, models, start):
    datasets = {(int(r["id"].split("/")[1]), r["id"].split("/")[2]): r for r in data["datasets"]}
    for record in (*datasets.values(), *models["models"].values()):
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Evaluation input changed")
    journal = ROOT / "evaluation.jsonl"
    events = history(journal)
    prior = max([models["elapsed"]] + [r["elapsed"] for r in events.values()])
    for i in range(5):
        w, _ = load_checkpoint(plan["teachers"][str(i)]["path"])
        p = {c: load_model(models["models"][f"{i}/{c}"]["path"])[0] for c in "AB"}
        for split in ("train", "validation"):
            target = ROOT / f"diagnostic-{i}-{split}.json"
            if not target.exists():
                d = read_data(datasets[(i, split)]["path"])
                original, aa, bb, braw, da, db = diagnostic(
                    w, d["boards"], d["paid"], d["mask"], d["base"], d["ties"], p["A"], p["B"]
                )
                index = np.arange(len(original))
                best = np.max(np.where(d["mask"], d["teacher"], -np.inf), axis=1)
                cells = {}
                for c, chosen, delta in (
                    ("E", original, np.zeros_like(da)),
                    ("A", aa, da),
                    ("B", bb, db),
                ):
                    q = np.where(d["mask"], (d["base"] + delta) / 1024, -np.inf)
                    mx = q.max(axis=1)
                    ce = np.log(np.exp(q - mx[:, None]).sum(axis=1)) + mx - q[index, d["actions"]]
                    cells[c] = {
                        "summary": summarize(
                            d["boards"], d["mask"], d["teacher"], d["actions"], chosen
                        ),
                        "ce": float(ce.mean()),
                        "abs_residual_mean": float(np.abs(delta[d["mask"]]).mean()),
                        "changed": int((chosen != original).sum()),
                        "degraded": int(
                            (
                                (best - d["teacher"][index, chosen])
                                > (best - d["teacher"][index, original]) + 1e-8
                            ).sum()
                        ),
                        "improved": int(
                            (
                                (best - d["teacher"][index, chosen])
                                < (best - d["teacher"][index, original]) - 1e-8
                            ).sum()
                        ),
                    }
                cells["prevented"] = int(((aa != original) & (bb == original)).sum())
                cells["b_clip_prevented"] = int(((braw != original) & (bb == original)).sum())
                cells["b_raw_changes"] = int((braw != original).sum())
                cells["total"] = len(original)
                cells["max_abs_b"] = float(np.max(np.abs(db[d["mask"]])))
                with target.open("x", encoding="utf-8") as f:
                    json.dump(cells, f, allow_nan=False)
        for j in range(200):
            seed = plan["seeds"]["evaluation"] + j
            chance, ties = randoms(seed)
            for c in "ABEF":
                key = f"{i}/{j}/{c}"
                if key in events:
                    continue
                guard(start, prior)
                mode = {"A": 0, "B": 1, "E": 2, "F": 3}[c]
                tick = time.perf_counter()
                r = play(w, p.get(c, p["A"]), chance, ties, mode)
                elapsed = time.perf_counter() - tick
                if c in "EF":
                    old = original_play(w, chance, ties, 0, mode - 1)
                    if old[0] != r[0] or not np.array_equal(old[10], r[6]):
                        raise ValueError("Original policy mismatch")
                _, tq, mask, truth = labels(w, r[4], r[5], ties[: r[2]])
                record = {
                    "id": key,
                    "model": i,
                    "condition": c,
                    "seed": seed,
                    "score": int(r[0]),
                    "max_tile": 1 << r[1],
                    "steps": r[2],
                    "over": bool(r[3]),
                    "truncated": not r[3],
                    "inference_seconds": elapsed,
                    "summary": summarize(r[4], mask, tq, truth, r[6]),
                    "elapsed": prior + time.monotonic() - start,
                    "rss": psutil.Process().memory_info().rss,
                }
                append(journal, record)
                events[key] = record
            if (j + 1) % 25 == 0:
                print(
                    f"evaluation model={i} seed={j + 1}/200 elapsed={record['elapsed']:.1f}s",
                    flush=True,
                )
    print(f"Completed {len(events)} games", flush=True)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("collect", "train", "evaluate"):
        raise ValueError("Use collect, train or evaluate")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Registered execution requires a clean worktree")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    plan = json.loads(PLAN.read_text())
    freeze_inputs(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        if sys.argv[1] == "collect":
            collect(plan, start)
        elif sys.argv[1] == "train":
            train(json.loads(Path("artifacts/phase610/data-manifest.json").read_text()), start)
        else:
            evaluate(
                plan,
                json.loads(Path("artifacts/phase610/data-manifest.json").read_text()),
                json.loads(Path("artifacts/phase610/model-manifest.json").read_text()),
                start,
            )
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
