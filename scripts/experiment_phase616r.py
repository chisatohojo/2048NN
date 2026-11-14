"""Run the fixed Stage-2 training, validation and evaluation protocol."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

from scripts.eval_phase616r import evaluation  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.train_phase616r import ROOT, check, train  # noqa: E402


def previous_clock(plan):
    previous, wall = plan["preflight_seconds"], None
    train_records = list(Store(ROOT / "train" / "records").iter_records())
    if train_records:
        last = train_records[-1][1]
        previous, wall = last["elapsed"], last["wall"]
    validation_count = 0
    for name in ("validation", "evaluation"):
        last = None
        count = 0
        for _, record in Store(ROOT / name / "records").iter_records():
            last = record
            count += 1
        if name == "validation":
            validation_count = count
        elif count and validation_count != 100:
            raise ValueError("Evaluation records exist before validation completion")
        if last is not None:
            if len(train_records) != 150:
                raise ValueError("Evaluation records exist before training completion")
            previous, wall = last["elapsed"], last["wall"]
    return previous + (max(0.0, time.time()-wall) if wall is not None else 0.0)


def record_models(plan):
    train_root = ROOT / "train"
    records = list(Store(train_root / "records").iter_records())
    if len(records) != 150:
        raise ValueError("Training incomplete")
    models = []
    for i in range(5):
        entry = records[i*30+29][1]
        path = train_root / entry["checkpoint"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != entry["checkpoint_sha256"]:
            raise ValueError("Trained checkpoint changed")
        models.append({"model": i, "path": str(path), "sha256": actual,
                       "source_sha256": plan["models"][str(i)]["sha256"],
                       "updates": entry["updates"]})
    target = ROOT / "trained-models.json"
    payload = json.dumps(models, indent=2)+"\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing trained model manifest differs")
    if not target.exists():
        with target.open("x", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())


def main():
    started = time.monotonic()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Committed plan and clean worktree required")
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    check(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        previous = previous_clock(plan)
        if not train(plan, started, previous):
            return
        record_models(plan)
        if not evaluation(plan, started, previous, "validation", plan["validation_seed_start"], 20):
            return
        evaluation(plan, started, previous, "evaluation", plan["eval_seed_start"], 400)
        check(plan)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
