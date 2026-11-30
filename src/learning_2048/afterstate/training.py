"""Deterministic CPU Afterstate TD with an independent frozen target."""

import io
import zlib

import numpy as np
import torch
from torch import nn

from learning_2048.afterstate.game import binary, unbinary
from learning_2048.afterstate.search import SCALE, choose, greedy, next_choices
from learning_2048.afterstate.value import (
    MAX_VALUE,
    feature_batch,
    initialize,
    pack,
    unpack,
)


class ValueNetwork(nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.layers = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(array.copy())) for array in unpack(raw)]
        )

    def forward(self, active):
        w1, b1, w2, b2, w3, b3 = self.layers
        first = torch.tanh(w1[active].sum(dim=1) + b1)
        return (torch.tanh(first @ w2 + b2) @ w3 + b3).squeeze(1)

    def arrays(self):
        return tuple(p.detach().numpy() for p in self.layers)

    def weights(self):
        return pack(self.arrays())


class Replay:
    def __init__(self, capacity):
        self.data = np.zeros((capacity, 2, 16), dtype=np.int8)
        self.cursor = self.size = 0

    def append(self, after, spawned):
        self.data[self.cursor, 0] = after
        self.data[self.cursor, 1] = spawned
        self.cursor = (self.cursor + 1) % len(self.data)
        self.size = min(self.size + 1, len(self.data))

    def sample(self, rng, batch_size):
        return self.data[rng.choice(self.size, batch_size, replace=False)]

    def snapshot(self):
        return {
            "size": self.size,
            "cursor": self.cursor,
            "boards": binary(zlib.compress(self.data[: self.size].tobytes(), 1)),
        }

    def restore(self, row):
        size, cursor = row["size"], row["cursor"]
        if not (0 <= size <= len(self.data) and 0 <= cursor < len(self.data)):
            raise ValueError("Invalid replay ring snapshot")
        if size < len(self.data) and cursor != size:
            raise ValueError("Replay ring cursor does not match size")
        stored = np.frombuffer(zlib.decompress(unbinary(row["boards"])), dtype=np.int8)
        self.data[:size] = stored.reshape(size, 2, 16)
        self.size, self.cursor = size, cursor


def input_features(boards):
    return torch.from_numpy(feature_batch(np.ascontiguousarray(boards)))


def check_values(tensor):
    if not torch.isfinite(tensor).all() or torch.any(torch.abs(tensor) > MAX_VALUE):
        raise FloatingPointError("Non-finite or extreme afterstate training value")


@torch.no_grad()
def target_values(network, spawned):
    boards, rewards, mask = next_choices(np.ascontiguousarray(spawned))
    ranked = torch.full(mask.shape, -torch.inf)
    if mask.any():
        selected = network(input_features(boards[mask]))
        check_values(selected)
        ranked[torch.from_numpy(mask)] = selected + torch.from_numpy(
            rewards[mask].astype(np.float32) / SCALE
        )
    targets = torch.where(torch.from_numpy(mask.any(axis=1)), ranked.max(dim=1).values, 0)
    check_values(targets)
    return targets


def distribution(values):
    values = values.detach()
    return [
        float(values.mean()),
        float(values.std(unbiased=False)),
        float(values.min()),
        float(values.max()),
    ]


class Learner:
    def __init__(self, lineage, plan):
        self.plan = plan
        self.initial = initialize(lineage["initialization_seed"])
        self.online = ValueNetwork(self.initial)
        self.target = ValueNetwork(self.initial).requires_grad_(False)
        self.target.eval()
        self.parameters = self.online.arrays()
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=plan["learning_rate"], foreach=False
        )
        self.replay = Replay(plan["capacity"])
        self.exploration = np.random.default_rng(lineage["exploration_seed"])
        self.sampling = np.random.default_rng(lineage["sampling_seed"])
        self.steps = self.updates = self.syncs = self.random_actions = 0

    def act(self, choices):
        legal = choices[2]
        if self.exploration.random() < self.plan["epsilon"]:
            self.random_actions += 1
            return int(self.exploration.choice(np.flatnonzero(legal)))
        return choose(greedy(choices, self.parameters), legal)

    def observe(self, after, spawned):
        self.replay.append(after, spawned)
        self.steps += 1
        if self.steps % self.plan["update_every"] or self.replay.size < self.plan["warmup"]:
            return None
        sample = self.replay.sample(self.sampling, self.plan["batch"])
        targets = target_values(self.target, sample[:, 1])
        predicted = self.online(input_features(sample[:, 0]))
        check_values(predicted)
        loss = torch.nn.functional.huber_loss(predicted, targets, delta=1.0)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite afterstate loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(torch.stack([p.grad.norm() for p in self.online.parameters()]).norm())
        if not np.isfinite(gradient) or gradient > self.plan["gradient_bound"]:
            raise FloatingPointError("Non-finite or extreme afterstate gradient")
        self.optimizer.step()
        self.updates += 1
        for p in self.online.parameters():
            if not torch.isfinite(p).all():
                raise FloatingPointError("Non-finite updated weights")
        if self.updates % self.plan["sync_every"] == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.syncs += 1
        return {
            "step": self.steps,
            "update": self.updates,
            "loss": float(loss.detach()),
            "td_abs": float((targets - predicted.detach()).abs().mean()),
            "value": distribution(predicted),
            "target": distribution(targets),
            "gradient_l2": gradient,
        }

    def weight_distance(self):
        return float(
            np.linalg.norm(
                np.frombuffer(self.online.weights(), "<f4").astype(np.float64)
                - np.frombuffer(self.initial, "<f4")
            )
        )

    def snapshot(self):
        blob = io.BytesIO()
        torch.save(self.optimizer.state_dict(), blob)
        return {
            "online": binary(self.online.weights()),
            "target": binary(self.target.weights()),
            "optimizer": binary(blob.getvalue()),
            "replay": self.replay.snapshot(),
            "exploration_rng": self.exploration.bit_generator.state,
            "sampling_rng": self.sampling.bit_generator.state,
            "steps": self.steps,
            "updates": self.updates,
            "syncs": self.syncs,
            "random_actions": self.random_actions,
        }

    def restore(self, row):
        self.online.load_state_dict(ValueNetwork(unbinary(row["online"])).state_dict())
        self.target.load_state_dict(ValueNetwork(unbinary(row["target"])).state_dict())
        self.optimizer.load_state_dict(
            torch.load(
                io.BytesIO(unbinary(row["optimizer"])), map_location="cpu", weights_only=True
            )
        )
        self.replay.restore(row["replay"])
        self.exploration.bit_generator.state = row["exploration_rng"]
        self.sampling.bit_generator.state = row["sampling_rng"]
        self.steps, self.updates = row["steps"], row["updates"]
        self.syncs, self.random_actions = row["syncs"], row["random_actions"]
