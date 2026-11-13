"""Collect fixed one-step games and label balanced, game-separated datasets."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase66.student import load_model  # noqa: E402
from learning_2048_phase68.kernel import labels, play  # noqa: E402

ROOT = Path("runs/phase68-main")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source(paths):
    boards, paid = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            boards.append(data["boards"].copy())
            paid.append(data["paid"].copy())
    return np.concatenate(boards), np.concatenate(paid)


def sample(data, count, rng):
    ids = rng.choice(len(data[0]), size=count, replace=False)
    return data[0][ids], data[1][ids]


def main():
    start = time.monotonic()
    prereg = json.loads(Path("configs/phase68-plan.json").read_text())
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Preregistration must be committed and worktree clean")
    for path, digest in prereg["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Registered source changed: {path}")
    if sha("runs/phase68-gate/zero.npz") != prereg["zero_model_sha256"]:
        raise ValueError("Zero model changed")
    prior = json.loads(Path("configs/phase67-preregistration.json").read_text())
    journal = Path("runs/phase66-main/events.jsonl")
    if sha(journal) != prior["phase66_journal_sha256"]:
        raise ValueError("Prior data ledger changed")
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    old_data = [r for r in records if r["phase"] == "data"]
    if len(old_data) != 500 or any(sha(r["path"]) != r["sha256"] for r in old_data):
        raise ValueError("Prior teacher data changed")
    if ROOT.exists():
        raise FileExistsError("Data directory exists; inspect existing results before restart")
    ROOT.mkdir(parents=True)
    weights_plan = json.loads(Path("configs/phase67-preregistration.json").read_text())
    params, _ = load_model("runs/phase68-gate/zero.npz")
    ledger = []
    for i in range(5):
        teacher = weights_plan["teachers"][str(i)]
        if sha(teacher["path"]) != teacher["sha256"]:
            raise ValueError("Teacher mismatch")
        weights, _ = load_checkpoint(teacher["path"])
        folders = []
        for split in ("train", "validation"):
            paths = sorted(
                Path(f"runs/phase66-main/teacher-data/model-{i}/{split}").glob("game-*.npz")
            )
            if len(paths) != (80 if split == "train" else 20):
                raise ValueError("Unexpected number of teacher games")
            folders.append(paths)
        one_paths = [[], []]
        for j in range(40):
            if psutil.Process().memory_info().rss > 1073741824 or time.monotonic() - start > 6900:
                raise RuntimeError("Resource limit reached")
            if sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) > 2100000000:
                raise RuntimeError("Output limit reached")
            seed = prereg["one_step_seed_start"] + i * 1000 + j
            chance = np.random.default_rng(seed).random((4002, 2))
            ties = np.random.default_rng(seed + 2**40).random(4000)
            r = play(weights, params, chance, ties, 1, True)
            split = 0 if j < 30 else 1
            path = ROOT / f"one-step-{i}-{j:02}.npz"
            with path.open("xb") as f:
                np.savez_compressed(f, boards=r[4], paid=r[5], actions=r[6], seed=seed)
            one_paths[split].append(path)
        teacher_train, teacher_val = source(folders[0]), source(folders[1])
        one_train, one_val = source(one_paths[0]), source(one_paths[1])
        rng = np.random.default_rng(prereg["sampling_seed_start"] + i)
        t = sample(teacher_train, 20000, rng)
        m0 = sample(teacher_train, 10000, rng)
        m1 = sample(one_train, 10000, rng)
        v0 = sample(teacher_val, 1000, rng)
        v1 = sample(one_val, 1000, rng)
        for name, data in (
            ("T", t),
            ("M", tuple(np.concatenate(x) for x in zip(m0, m1, strict=True))),
            ("validation", tuple(np.concatenate(x) for x in zip(v0, v1, strict=True))),
        ):
            board, paid = data
            ties = rng.random(len(board))
            base, target, mask, action = labels(weights, board, paid, ties)
            path = ROOT / f"dataset-{i}-{name}.npz"
            with path.open("xb") as f:
                np.savez_compressed(
                    f,
                    boards=board,
                    paid=paid,
                    base=base,
                    teacher=target,
                    mask=mask,
                    actions=action,
                    ties=ties,
                )
            ledger.append(
                {
                    "model": i,
                    "split": name,
                    "path": str(path),
                    "sha256": sha(path),
                    "states": len(board),
                    "teacher_evaluations": len(board),
                }
            )
        print(f"prepared model={i} elapsed={time.monotonic() - start:.1f}s", flush=True)
    record = {
        "datasets": ledger,
        "one_step_files": {str(p): sha(p) for p in sorted(ROOT.glob("one-step-*.npz"))},
        "elapsed": time.monotonic() - start,
        "rss_bytes": psutil.Process().memory_info().rss,
    }
    with (ROOT / "data-manifest.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("Data preparation complete", flush=True)


if __name__ == "__main__":
    main()
