"""Small isolated smoke test; uses no training, evaluation or diagnostic seed."""

import hashlib
import json
import os
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play  # noqa: E402
from learning_2048_phase66.kernel import collect_teacher, student_game  # noqa: E402
from learning_2048_phase66.student import load_dataset, load_model, save_model, train  # noqa: E402


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = json.loads(Path("configs/phase66-plan.json").read_text(encoding="utf-8"))
    root = Path("runs/phase66-smoke")
    root.mkdir(parents=True, exist_ok=False)
    out = Path("artifacts/phase66")
    out.mkdir(parents=True, exist_ok=True)
    w, _ = load_checkpoint(plan["teachers"]["0"]["path"])
    before = hashlib.sha256(w.tobytes()).hexdigest()
    t = time.monotonic()
    paths = []
    for i in range(2):
        seed = plan["smoke_seed"] + i
        cap = 250
        chance = np.random.default_rng(seed).random((cap + 2, 2))
        ties = np.random.default_rng(seed + 2**40).random(cap)
        r = collect_teacher(w, chance, ties)
        ref = play(w, chance, ties, 0, 2)
        assert r[7].tolist() == ref[10].tolist() and r[8] == ref[0]
        path = root / f"trace-{i}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, boards=r[0], paid=r[6], mask=r[2], actions=r[7])
        paths.append(path)
    fixed = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    tr = load_dataset([paths[0]])
    va = load_dataset([paths[1]])
    model, hist = train(
        tr,
        va,
        seed=plan["student"]["model_seed_start"],
        epochs=1,
        batch_size=1024,
        lr=0.001,
        directory=root / "checkpoint",
        metadata={"smoke": True},
        guard=lambda: None,
    )
    path = root / "model.npz"
    save_model(path, model, {"smoke": True})
    params, _ = load_model(path)
    seed = plan["smoke_seed"] + 2
    chance = np.random.default_rng(seed).random((252, 2))
    ties = np.random.default_rng(seed + 2**40).random(250)
    a = student_game(w, params, chance, ties, False)
    b = student_game(w, params, chance, ties, True)
    assert a[0:8] == b[0:8] and np.array_equal(a[9], b[9])
    assert hashlib.sha256(w.tobytes()).hexdigest() == before and fixed == [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    ]
    row = {
        "teacher_trace_games": 2,
        "train_steps": int(len(tr[0])),
        "validation_steps": int(len(va[0])),
        "teacher_agreement": b[8] / b[2],
        "history": hist,
        "seconds": time.monotonic() - t,
        "rss_bytes": psutil.Process().memory_info().rss,
        "teacher_and_trace_unchanged": True,
        "student_resume_test": "unit-tested",
        "seeds": list(range(plan["smoke_seed"], plan["smoke_seed"] + 3)),
    }
    with (out / "smoke.json").open("x", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
        f.write("\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
