"""Registered, fixed-budget residual training and evaluation."""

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

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play as original_play  # noqa: E402
from learning_2048_phase66.student import Student, load_model, save_model  # noqa: E402
from learning_2048_phase67.analysis import summarize  # noqa: E402
from learning_2048_phase68.kernel import labels, play  # noqa: E402

ROOT = Path("runs/phase68-main")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard(start, previous):
    if (
        psutil.Process().memory_info().rss > 1073741824
        or previous + time.monotonic() - start > 6900
    ):
        raise RuntimeError("Resource limit reached")
    if sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) > 2100000000:
        raise RuntimeError("Output limit reached")


def read_data(path):
    with np.load(path, allow_pickle=False) as f:
        return {
            k: f[k].copy() for k in ("boards", "paid", "base", "teacher", "mask", "actions", "ties")
        }


def make_model(seed):
    torch.manual_seed(seed)
    model = Student()
    torch.nn.init.zeros_(model.layers[4].weight)
    torch.nn.init.zeros_(model.layers[4].bias)
    return model


def train(data, model_index, condition, start, previous):
    source = "T" if condition in "AC" else "M"
    weighting = condition in "CD"
    d = read_data(data[(model_index, source)]["path"])
    b, paid, legal = (torch.from_numpy(d[k]) for k in ("boards", "paid", "mask"))
    base = torch.from_numpy((d["base"] / 1024).astype(np.float32))
    targets = torch.from_numpy(d["actions"].astype(np.int64))
    q = np.where(d["mask"], d["teacher"], -np.inf)
    sorted_q = np.sort(q, axis=1)
    gaps = np.where(np.isfinite(sorted_q[:, -2]), sorted_q[:, -1] - sorted_q[:, -2], 0)
    positive = gaps[gaps > 0]
    median = float(np.median(positive)) if len(positive) else 1.0
    factors = np.clip(gaps / median, 0.25, 4.0).astype(np.float32)
    factors /= factors.mean()
    importance = torch.from_numpy(factors if weighting else np.ones_like(factors))
    model = make_model(680000 + model_index)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(680100 + model_index)
    folder = ROOT / "models" / str(model_index) / condition
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": model_index,
        "condition": condition,
        "data_sha256": data[(model_index, source)]["sha256"],
        "median_positive_gap": median,
        "gap_weighted": weighting,
        "alpha": 0.001,
    }
    checkpoints = sorted(folder.glob("epoch-*.pt"))
    history, first = [], 0
    if checkpoints:
        checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        if checkpoint["metadata"] != metadata:
            raise ValueError("Checkpoint mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["generator"])
        history, first = checkpoint["history"], checkpoint["epoch"]
    for epoch in range(first, 4):
        guard(start, previous)
        order = torch.randperm(len(b), generator=generator)
        total, count = 0.0, 0
        for offset in range(0, len(order), 512):
            idx = order[offset : offset + 512]
            x = torch.cat(
                (
                    b[idx].clamp(0, 15).float() / 15,
                    paid[idx].float().reshape(-1, 1),
                    legal[idx].float(),
                ),
                dim=1,
            )
            delta = model.layers(x)
            logits = (base[idx] + delta).masked_fill(~legal[idx], -1e9)
            loss = (
                torch.nn.functional.cross_entropy(logits, targets[idx], reduction="none")
                * importance[idx]
            ).mean()
            loss = loss + 0.001 * delta[legal[idx]].square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite residual loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
            count += 1
        history.append({"epoch": epoch + 1, "loss": total / len(b), "updates": count})
        state = {
            "epoch": epoch + 1,
            "metadata": metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "generator": generator.get_state(),
            "history": history,
        }
        with (folder / f"epoch-{epoch + 1:02}.pt").open("xb") as f:
            torch.save(state, f)
    final = folder / "student.npz"
    if final.exists():
        _, old = load_model(final)
        if old != metadata:
            raise ValueError("Saved student metadata mismatch")
    else:
        save_model(final, model, metadata)
    return {"path": str(final), "sha256": sha(final), "metadata": metadata, "history": history}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("train", "evaluate"):
        raise ValueError("Use train or evaluate")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Registered run requires clean worktree")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    plan = json.loads(Path("configs/phase68-plan.json").read_text())
    data_manifest = json.loads(Path("artifacts/phase68/data-manifest.json").read_text())
    for path, digest in plan["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Source changed: {path}")
    data = {(r["model"], r["split"]): r for r in data_manifest["datasets"]}
    for record in data.values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Dataset changed")
    old = json.loads(Path("configs/phase67-preregistration.json").read_text())
    for teacher in old["teachers"].values():
        if sha(teacher["path"]) != teacher["sha256"]:
            raise ValueError("Teacher changed")
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        if sys.argv[1] == "train":
            previous = data_manifest["elapsed"]
            result = {}
            for i in range(5):
                for condition in "ABCD":
                    result[f"{i}/{condition}"] = train(data, i, condition, start, previous)
                    print(
                        f"trained {i}/{condition} "
                        f"elapsed={previous + time.monotonic() - start:.1f}s",
                        flush=True,
                    )
            out = ROOT / "trained-manifest.json"
            payload = {"models": result, "elapsed": previous + time.monotonic() - start}
            if out.exists():
                raise ValueError("Training manifest already exists; inspect before proceeding")
            with out.open("x", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            return
        models = json.loads(Path("artifacts/phase68/trained-manifest.json").read_text())
        for record in models["models"].values():
            if sha(record["path"]) != record["sha256"]:
                raise ValueError("Residual model changed")
        previous = models["elapsed"]
        events_path = ROOT / "evaluation.jsonl"
        rows = (
            [json.loads(x) for x in events_path.read_text().splitlines()]
            if events_path.exists()
            else []
        )
        events = {x["id"]: x for x in rows}
        if len(events) != len(rows):
            raise ValueError("Duplicate evaluation event")
        previous = max([previous] + [x["elapsed"] for x in rows])
        for i in range(5):
            weights, _ = load_checkpoint(old["teachers"][str(i)]["path"])
            params = {c: load_model(models["models"][f"{i}/{c}"]["path"])[0] for c in "ABCD"}
            diagnostic = read_data(data[(i, "validation")]["path"])
            diag_path = ROOT / f"diagnostic-{i}.json"
            if not diag_path.exists():
                from learning_2048_phase14.kernel import choose
                from learning_2048_phase68.kernel import residual_values

                counts = {}
                for c in "ABCDEF":
                    chosen = []
                    for j, board in enumerate(diagnostic["boards"]):
                        if c in "EF":
                            values = np.where(
                                diagnostic["mask"][j],
                                diagnostic["base" if c == "E" else "teacher"][j],
                                -np.inf,
                            )
                        else:
                            values, _ = residual_values(
                                weights, board, diagnostic["paid"][j], params[c]
                            )
                        chosen.append(
                            int(choose(values, diagnostic["mask"][j], diagnostic["ties"][j]))
                        )
                    counts[c] = summarize(
                        diagnostic["boards"],
                        diagnostic["mask"],
                        diagnostic["teacher"],
                        diagnostic["actions"],
                        np.asarray(chosen),
                    )
                with diag_path.open("x", encoding="utf-8") as f:
                    json.dump(counts, f)
            for j in range(200):
                seed = plan["evaluation_seed_start"] + j
                chance = np.random.default_rng(seed).random((4002, 2))
                ties = np.random.default_rng(seed + 2**40).random(4000)
                for c in "ABCDEF":
                    key = f"{i}/{j}/{c}"
                    if key in events:
                        continue
                    guard(start, previous)
                    tick = time.perf_counter()
                    result = play(
                        weights,
                        params.get(c, params["A"]),
                        chance,
                        ties,
                        1 if c == "E" else 2 if c == "F" else 0,
                        True,
                    )
                    inference = time.perf_counter() - tick
                    if c in "EF":
                        ref = original_play(weights, chance, ties, 0, 1 if c == "E" else 2)
                        if ref[0] != result[0] or not np.array_equal(ref[10], result[6]):
                            raise ValueError("Reference behavior mismatch")
                    _, tq, mask, action = labels(weights, result[4], result[5], ties[: result[2]])
                    summary = summarize(result[4], mask, tq, action, result[6])
                    row = {
                        "id": key,
                        "model": i,
                        "seed": seed,
                        "condition": c,
                        "score": int(result[0]),
                        "max_tile": 1 << result[1],
                        "steps": result[2],
                        "over": bool(result[3]),
                        "truncated": not result[3],
                        "inference_seconds": inference,
                        "summary": summary,
                        "elapsed": previous + time.monotonic() - start,
                        "rss": psutil.Process().memory_info().rss,
                    }
                    with events_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    events[key] = row
                if (j + 1) % 25 == 0:
                    print(
                        f"evaluation model={i} seed={j + 1}/200 elapsed={row['elapsed']:.1f}",
                        flush=True,
                    )
        print(f"Complete events={len(events)}", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
