"""Small masked student network, numeric checkpoint and deterministic training."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(21, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4)
        )

    def forward(self, boards, paid, legal):
        x = torch.cat(
            (boards.clamp(0, 15).float() / 15.0, paid.float().reshape(-1, 1), legal.float()), dim=1
        )
        return self.layers(x).masked_fill(~legal.bool(), -1e9)


def arrays(model):
    layers = model.layers
    return tuple(
        layers[i].weight.detach().cpu().numpy().copy()
        if k == 0
        else layers[i].bias.detach().cpu().numpy().copy()
        for i in (0, 2, 4)
        for k in (0, 1)
    )


def save_model(path, model, metadata):
    path = Path(path)
    payload = {f"p{i}": x for i, x in enumerate(arrays(model))}
    payload["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    with path.open("xb") as out:
        np.savez_compressed(out, **payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path):
    with np.load(path, allow_pickle=False) as f:
        params = tuple(f[f"p{i}"].copy() for i in range(6))
        metadata = json.loads(str(f["metadata"]))
    shapes = ((64, 21), (64,), (32, 64), (32,), (4, 32), (4,))
    if any(
        x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all()
        for x, shape in zip(params, shapes, strict=True)
    ):
        raise ValueError("Invalid student checkpoint")
    return params, metadata


def load_dataset(paths):
    data = {k: [] for k in ("boards", "paid", "mask", "actions")}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            for k in data:
                data[k].append(f[k].copy())
    if not paths:
        raise ValueError("Empty dataset")
    return tuple(torch.from_numpy(np.concatenate(data[k])) for k in data)


def train(data, validation, *, seed, epochs, batch_size, lr, directory, metadata, guard):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    model = Student()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(directory.glob("epoch-*.pt"))
    history = []
    first = 0
    if checkpoints:
        checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        if (
            checkpoint["metadata"] != metadata
            or checkpoints[-1].name != f"epoch-{checkpoint['epoch']:02d}.pt"
        ):
            raise ValueError("Student training checkpoint identity mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["generator"])
        first = checkpoint["epoch"]
        history = checkpoint["history"]
    x, paid, legal, actions = data
    vx, vp, vl, va = validation
    if len(x) == 0 or len(vx) == 0:
        raise ValueError("Empty training or validation data")
    for epoch in range(first, epochs):
        guard()
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            logits = model(x[ids], paid[ids], legal[ids])
            loss = nn.functional.cross_entropy(logits, actions[ids].long())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            if start % (batch_size * 50) == 0:
                guard()
        with torch.no_grad():
            right = 0
            for start in range(0, len(vx), batch_size):
                pred = model(
                    vx[start : start + batch_size],
                    vp[start : start + batch_size],
                    vl[start : start + batch_size],
                ).argmax(dim=1)
                right += int((pred == va[start : start + batch_size]).sum())
        history.append(
            {"epoch": epoch + 1, "loss": total / len(x), "validation_accuracy": right / len(vx)}
        )
        state = {
            "epoch": epoch + 1,
            "metadata": metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "generator": generator.get_state(),
            "history": history,
        }
        with (directory / f"epoch-{epoch + 1:02d}.pt").open("xb") as out:
            torch.save(state, out)
    return model, history
