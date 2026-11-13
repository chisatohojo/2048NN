"""Pre-study zero-residual equivalence and 128-state memorization gate."""

import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from learning_2048_phase14.kernel import choose  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import action_values_depth  # noqa: E402
from learning_2048_phase66.student import Student, arrays, load_model, save_model  # noqa: E402
from learning_2048_phase68.kernel import labels, play, residual_values  # noqa: E402


def main():
    torch.set_num_threads(1)
    plan = json.loads(Path("configs/phase67-preregistration.json").read_text())
    torch.manual_seed(680000)
    model = Student()
    torch.nn.init.zeros_(model.layers[4].weight)
    torch.nn.init.zeros_(model.layers[4].bias)
    params = arrays(model)
    paths = sorted(Path("runs/phase66-main/teacher-data/model-0/train").glob("game-*.npz"))
    boards, paid = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            boards.extend(data["boards"])
            paid.extend(data["paid"])
        if len(boards) >= 10000:
            break
    boards = np.asarray(boards[:10000], dtype=np.int8)
    paid = np.asarray(paid[:10000], dtype=np.bool_)
    ties = np.random.default_rng(88000000000000).random(10000)
    weights, _ = load_checkpoint(plan["teachers"]["0"]["path"])
    before = hashlib.sha256(weights.tobytes()).hexdigest()
    for i in range(len(boards)):
        a, legal, _ = action_values_depth(weights, boards[i], 0, paid[i], 1)
        b, mask = residual_values(weights, boards[i], paid[i], params)
        if not np.array_equal(legal, mask) or not np.array_equal(a, b):
            raise ValueError("Zero residual values differ")
        if choose(a, legal, ties[i]) != choose(b, mask, ties[i]):
            raise ValueError("Zero residual action differs")
    for i in range(5):
        w, _ = load_checkpoint(plan["teachers"][str(i)]["path"])
        seed = 88000001000000 + i
        chance = np.random.default_rng(seed).random((4002, 2))
        tie = np.random.default_rng(seed + 2**40).random(4000)
        a = play(w, params, chance, tie, 1, True)
        b = play(w, params, chance, tie, 0, True)
        if a[:4] != b[:4] or not np.array_equal(a[6], b[6]):
            raise ValueError("Zero residual trajectory differs")
    folder = Path("runs/phase68-gate")
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "zero.npz"
    digest = save_model(model_path, model, {"kind": "zero-residual-gate"})
    restored, _ = load_model(model_path)
    if not all(np.array_equal(a, b) for a, b in zip(params, restored, strict=True)):
        raise ValueError("Save and restore differ")
    unique = list(dict.fromkeys((x.tobytes(), bool(p)) for x, p in zip(boards, paid, strict=True)))[
        :128
    ]
    x = np.stack([np.frombuffer(b, np.int8) for b, _ in unique])
    h = np.asarray([p for _, p in unique], np.bool_)
    base, _, mask, action = labels(weights, x, h, ties[:128])
    tx, th, tm = torch.from_numpy(x.copy()), torch.from_numpy(h), torch.from_numpy(mask)
    tb = torch.from_numpy(base.astype(np.float32) / 1024.0)
    target = torch.from_numpy(action.astype(np.int64))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3000):
        delta = model(tx, th, tm)
        logits = (tb + delta).masked_fill(~tm, -1e9)
        loss = torch.nn.functional.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    accuracy = float((logits.argmax(1) == target).float().mean())
    if accuracy < 0.99 or hashlib.sha256(weights.tobytes()).hexdigest() != before:
        raise ValueError("Memorization or frozen weight gate failed")
    result = {
        "boards": len(boards),
        "game_trajectories": 5,
        "zero_model_sha256": digest,
        "overfit_states": len(unique),
        "overfit_accuracy": accuracy,
        "overfit_loss": float(loss.detach()),
        "weights_unchanged": True,
    }
    out = Path("artifacts/phase68/gate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
