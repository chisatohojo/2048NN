"""Teacher regret, distribution summaries and bounded DAgger fine-tuning."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from learning_2048_phase66.student import Student, load_dataset, save_model


def summarize(boards, masks, teacher_q, teacher_actions, chosen):
    n = len(chosen)
    if n == 0 or not masks[np.arange(n), chosen].all():
        raise ValueError("Invalid action trajectory")
    best = np.max(np.where(masks, teacher_q, -np.inf), axis=1)
    selected = teacher_q[np.arange(n), chosen]
    gap = np.maximum(0.0, best - selected)
    mismatch = chosen != teacher_actions
    maximum = np.max(boards, axis=1)
    empty = np.sum(boards == 0, axis=1)
    legal = np.sum(masks, axis=1)
    times = np.arange(n)
    groups = {
        "step": np.digitize(times, [50, 100, 200, 400, 800]),
        "max_rank": np.digitize(maximum, [8, 9, 10, 11, 12]),
        "empty": empty,
        "legal": legal,
        "last20": (times >= max(0, n - 20)).astype(np.int8),
    }
    buckets = {}
    for name, group in groups.items():
        buckets[name] = {}
        for key in np.unique(group):
            selected_mask = group == key
            buckets[name][str(int(key))] = {
                "n": int(selected_mask.sum()),
                "mismatch": int(mismatch[selected_mask].sum()),
                "regret_sum": float(gap[selected_mask].sum()),
                "regret_1024": int(np.sum(gap[selected_mask] >= 1024)),
                "best_q_sum": float(best[selected_mask].sum()),
            }
    return {
        "steps": n,
        "agreement": int((~mismatch).sum()),
        "regret_sum": float(gap.sum()),
        "regret_1024": int(np.sum(gap >= 1024)),
        "max_regret": float(gap.max()),
        "groups": buckets,
    }


def train_round(old_paths, new_paths, start_checkpoint, destination, *, seed, metadata, guard):
    if not new_paths:
        raise ValueError("No student-visited states")
    old = load_dataset(old_paths)
    new = load_dataset(new_paths)
    rng = np.random.default_rng(seed)
    old_idx = torch.from_numpy(rng.integers(len(old[0]), size=20000))
    new_idx = torch.from_numpy(rng.integers(len(new[0]), size=20000))
    data = tuple(torch.cat((a[old_idx], b[new_idx])) for a, b in zip(old, new, strict=True))
    original = torch.load(start_checkpoint, map_location="cpu", weights_only=True)
    model = Student()
    model.load_state_dict(original["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.load_state_dict(original["optimizer"])
    for group in optimizer.param_groups:
        if group["lr"] != 0.001:
            raise ValueError("Unexpected learning rate")
    shuffle = torch.Generator().manual_seed(seed + 1)
    x, paid, legal, target = data
    history = []
    updates = 0
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(dest.glob("epoch-*.pt"))
    first = 0
    if checkpoints:
        checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        if checkpoint["metadata"] != metadata or checkpoint["epoch"] not in (1, 2):
            raise ValueError("DAgger checkpoint identity mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        shuffle.set_state(checkpoint["shuffle_state"])
        history = checkpoint["history"]
        first = checkpoint["epoch"]
        updates = history[-1]["updates"]
    for epoch in range(first, 2):
        guard()
        order = torch.randperm(len(x), generator=shuffle)
        total = 0.0
        for start in range(0, len(x), 1024):
            idx = order[start : start + 1024]
            loss = nn.functional.cross_entropy(
                model(x[idx], paid[idx], legal[idx]), target[idx].long()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DAgger loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
            updates += 1
        history.append({"epoch": epoch + 1, "loss": total / len(x), "updates": updates})
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "metadata": metadata,
            "shuffle_state": shuffle.get_state(),
            "history": history,
        }
        with (dest / f"epoch-{epoch + 1:02}.pt").open("xb") as out:
            torch.save(state, out)
    if updates != 80:
        raise ValueError("Unexpected DAgger update count")
    digest = save_model(dest / "student.npz", model, metadata)
    return digest, history
