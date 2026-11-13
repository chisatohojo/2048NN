"""Fixed 128-state implementation and memorization audit, not a policy experiment."""

import json
import os
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose  # noqa: E402
from learning_2048_phase66.kernel import student_values  # noqa: E402
from learning_2048_phase66.student import Student, arrays, load_model  # noqa: E402


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = json.loads(Path("configs/phase66-plan.json").read_text(encoding="utf-8"))
    file = Path("runs/phase66-main/teacher-data/model-0/train/game-0000.npz")
    with np.load(file, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        board = f["boards"].copy()
        paid = f["paid"].copy()
        mask = f["mask"].copy()
        action = f["actions"].copy()
        q = f["teacher_values"].copy()
        after = f["afterstates"].copy()
        gain = f["merge"].copy()
        bonus = f["bonus"].copy()
    ties = np.random.default_rng(meta["seed"] + 2**40).random(4000)
    indices = []
    seen = set()
    for i in range(len(board)):
        key = (board[i].tobytes(), bool(paid[i]), mask[i].tobytes())
        if key not in seen:
            indices.append(i)
            seen.add(key)
        if len(indices) == 128:
            break
    if len(indices) != 128:
        raise ValueError("Insufficient unique audit states")
    for i in indices:
        moves, g, legal = candidates(board[i])
        assert (
            np.array_equal(moves, after[i])
            and np.array_equal(g, gain[i])
            and np.array_equal(legal, mask[i])
        )
        assert int(choose(np.where(mask[i], q[i], -np.inf), mask[i], ties[i])) == int(action[i])
        for j in range(4):
            assert bonus[i, j] == (
                4096 if mask[i, j] and not paid[i] and max(after[i, j]) >= 11 else 0
            )
    idx = np.asarray(indices)
    x = torch.from_numpy(board[idx])
    h = torch.from_numpy(paid[idx])
    m = torch.from_numpy(mask[idx])
    y = torch.from_numpy(action[idx].astype(np.int64))
    torch.manual_seed(plan["student"]["model_seed_start"])
    model = Student()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    start = time.monotonic()
    with torch.no_grad():
        initial = float((model(x, h, m).argmax(1) == y).float().mean())
    for _ in range(2000):
        out = model(x, h, m)
        loss = torch.nn.functional.cross_entropy(out, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(x, h, m).numpy()
        final = float((logits.argmax(1) == y.numpy()).mean())
    params = arrays(model)
    mismatches = 0
    max_abs = 0.0
    for k in range(128):
        raw = student_values(board[idx[k]], bool(paid[idx[k]]), mask[idx[k]], *params)
        max_abs = max(max_abs, float(np.max(np.abs(raw[mask[idx[k]]] - logits[k, mask[idx[k]]]))))
        mismatches += int(np.argmax(raw) != np.argmax(logits[k]))
    result = {
        "source_file": str(file),
        "source_seed": meta["seed"],
        "indices": indices,
        "unique_states": 128,
        "epochs": 2000,
        "lr": 0.01,
        "initial_accuracy": initial,
        "final_accuracy": final,
        "loss": float(loss.detach()),
        "seconds": time.monotonic() - start,
        "torch_numba_argmax_mismatches": mismatches,
        "torch_numba_max_abs_error": max_abs,
        "direction_order": ["up", "right", "down", "left"],
        "teacher_q_min": float(q[idx][mask[idx]].min()),
        "teacher_q_max": float(q[idx][mask[idx]].max()),
        "student_logits_min": float(logits[mask[idx]].min()),
        "student_logits_max": float(logits[mask[idx]].max()),
        "teacher_labels_and_afterstates_match": True,
        "interpretation": "128 unique stored states, memorization audit only; "
        "no policy selected from this test",
    }
    # Verify an actual saved phase 6.6 model remains loadable and finite.
    _, checkpoint = load_model("runs/phase66-main/students/model-0/student.npz")
    assert checkpoint["model_index"] == 0
    p = Path("artifacts/phase67/audit.json")
    assert not p.exists()
    p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "indices"}), flush=True)


if __name__ == "__main__":
    main()
