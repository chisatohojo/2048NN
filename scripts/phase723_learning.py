"""New normalized online TD and exact dense-Adam tuple replay; old defaults unchanged."""

import io
import zlib

import numpy as np
import torch
from numba import njit
from torch import nn

from learning_2048.afterstate import local_fast, local_value
from learning_2048.afterstate.game import binary, unbinary
from learning_2048.afterstate.search import choose, next_choices, spawn_tree
from learning_2048.afterstate.training import Replay, input_features
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase719_learning import FastLocalNetwork


@njit(cache=True)
def indices(boards):
    out = np.empty((len(boards), 17), np.int64)
    for i, b in enumerate(boards):
        for p in range(17):
            code = 0
            for j in range(4):
                code += min(15, b[PATTERNS[p, j]]) * 16**j
            out[i, p] = code
    return out


@njit(cache=True)
def tuple_predict(boards, w):
    ids = indices(boards)
    out = np.zeros(len(boards), np.float64)
    for i in range(len(boards)):
        for p in range(17):
            out[i] += w[p, ids[i, p]]
    return out


class TupleNetwork(nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.weight = nn.Parameter(
            torch.from_numpy(np.frombuffer(raw, np.float32).reshape(17, 65536).copy())
        )

    def forward(self, active):
        boards = (active - torch.arange(16) * 18).numpy().astype(np.int8)
        ids = torch.from_numpy(indices(boards))
        return self.weight[torch.arange(17), ids].sum(dim=1)

    def weights(self):
        return self.weight.detach().numpy().tobytes()


def initialize(s):
    if s["table"]:
        return (
            np.random.default_rng(s["initialization_seed"])
            .uniform(-0.001, 0.001, (17, 65536))
            .astype(np.float32)
            .tobytes()
        )
    return local_value.initialize(s["initialization_seed"])


def predict(boards, raw, table):
    if table:
        w = (
            raw
            if isinstance(raw, np.ndarray)
            else np.frombuffer(raw, np.float32).reshape(17, 65536)
        )
        values = tuple_predict(boards, w)
        if not np.isfinite(values).all() or np.any(abs(values) > 1e6):
            raise FloatingPointError("Nonfinite tuple value")
        return values
    return local_fast.predict(boards, local_value.unpack(raw))


def search(ch, raw, table, depth):
    if not table:
        return local_fast.search(ch, local_value.unpack(raw), depth)
    after, reward, legal = ch
    q = np.full(4, -np.inf)
    if depth == 1:
        q[legal] = reward[legal] / 1024 + predict(after[legal], raw, True)
        return q, 1, int(legal.sum())
    spawned, roots, prob = spawn_tree(after, legal)
    leaves, gains, mask = next_choices(spawned)
    v = np.full(mask.shape, -np.inf)
    v[mask] = gains[mask] / 1024 + predict(leaves[mask], raw, True)
    best = np.where(mask.any(axis=1), v.max(axis=1), 0)
    q[legal] = reward[legal] / 1024 + np.bincount(roots, weights=prob * best, minlength=4)[legal]
    return q, 1 + len(spawned), int(mask.sum())


class Learner:
    def __init__(self, s, plan):
        self.spec, self.plan = s, plan
        self.initial = initialize(s)
        self.cls = TupleNetwork if s["table"] else FastLocalNetwork
        self.online = self.cls(self.initial)
        self.target = self.cls(self.initial).requires_grad_(False).eval() if s["replay"] else None
        self.optimizer = (
            torch.optim.Adam(self.online.parameters(), lr=0.001, foreach=False)
            if s["replay"]
            else None
        )
        self.replay = Replay(50000) if s["replay"] else None
        self.exploration = np.random.default_rng(s["exploration_seed"])
        self.sampling = np.random.default_rng(s["sampling_seed"])
        self.steps = self.updates = self.random_actions = self.syncs = 0

    def raw(self):
        return self.online.weights()

    def act(self, ch):
        if self.exploration.random() < 0.1:
            self.random_actions += 1
            return int(self.exploration.choice(np.flatnonzero(ch[2])))
        weights = self.online.weight.detach().numpy() if self.spec["table"] else self.raw()
        return choose(search(ch, weights, self.spec["table"], 1)[0], ch[2])

    @torch.no_grad()
    def targets(self, net, spawned):
        leaves, gains, mask = next_choices(np.ascontiguousarray(spawned))
        q = torch.full(mask.shape, -torch.inf)
        if mask.any():
            q[torch.from_numpy(mask)] = net(input_features(leaves[mask])) + torch.from_numpy(
                gains[mask].astype(np.float32) / 1024
            )
        return torch.where(torch.from_numpy(mask.any(axis=1)), q.max(dim=1).values, 0)

    def observe(self, after, post):
        self.steps += 1
        if self.spec["table"] and not self.spec["replay"]:
            w = self.online.weight.detach().numpy()
            from learning_2048_phase6.kernel import candidates

            ch = candidates(post)
            target = float(np.max(search(ch, w, True, 1)[0])) if ch[2].any() else 0.0
            value = float(tuple_predict(after[None], w)[0])
            error = target - value
            if not np.isfinite(error):
                raise FloatingPointError("Nonfinite direct tuple TD")
            ids = indices(after[None])[0]
            for p, index in enumerate(ids):
                w[p, index] = w[p, index] + 0.1 * error / 17
            self.updates += 1
            if not np.isfinite(error):
                raise FloatingPointError("Nonfinite direct tuple TD")
            return {
                "step": self.steps,
                "update": self.updates,
                "td_abs": abs(error),
                "loss": error**2 / 2,
                "value": value,
                "target": target,
                "gradient_l2": 17**0.5,
            }
        if self.spec["replay"]:
            self.replay.append(after, post)
            if self.steps % 16 or self.replay.size < 1024:
                return None
            batch = self.replay.sample(self.sampling, 128)
            target = self.targets(self.target, batch[:, 1])
            value = self.online(input_features(batch[:, 0]))
            error = target - value
            loss = torch.nn.functional.huber_loss(value, target, delta=1.0)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = float(torch.stack([p.grad.norm() for p in self.online.parameters()]).norm())
            self.optimizer.step()
        else:
            target = self.targets(self.online, post[None])
            value = self.online(input_features(after[None]))
            error = target - value
            loss = (error.square() / 2).mean()
            self.online.zero_grad(set_to_none=True)
            value.sum().backward()
            norm = sum(float(p.grad.square().sum()) for p in self.online.parameters())
            gradient = norm**0.5
            with torch.no_grad():
                scale = 0.1 * float(error.detach()[0]) / max(norm, 1e-12)
                for p in self.online.parameters():
                    p.add_(p.grad, alpha=scale)
        if not torch.isfinite(loss) or not np.isfinite(gradient):
            raise FloatingPointError("Nonfinite TD update")
        for p in self.online.parameters():
            if not torch.isfinite(p).all():
                raise FloatingPointError("Nonfinite parameter")
        self.updates += 1
        if self.target is not None and self.updates % 500 == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.syncs += 1
        return {
            "step": self.steps,
            "update": self.updates,
            "td_abs": float(error.detach().abs().mean()),
            "loss": float(loss.detach()),
            "value": float(value.detach().mean()),
            "target": float(target.mean()),
            "gradient_l2": gradient,
        }

    def snapshot(self):
        blob = io.BytesIO()
        torch.save(
            {
                "online": self.online.state_dict(),
                "target": self.target.state_dict() if self.target else None,
                "optimizer": self.optimizer.state_dict() if self.optimizer else None,
            },
            blob,
        )
        return {
            "state": binary(zlib.compress(blob.getvalue(), 1)),
            "replay": self.replay.snapshot() if self.replay else None,
            "exploration_rng": self.exploration.bit_generator.state,
            "sampling_rng": self.sampling.bit_generator.state,
            **{k: getattr(self, k) for k in ("steps", "updates", "random_actions", "syncs")},
            "spec": self.spec,
        }

    def restore(self, row):
        assert row["spec"] == self.spec
        state = torch.load(
            io.BytesIO(zlib.decompress(unbinary(row["state"]))),
            weights_only=True,
            map_location="cpu",
        )
        self.online.load_state_dict(state["online"])
        if self.target:
            self.target.load_state_dict(state["target"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.replay.restore(row["replay"])
        self.exploration.bit_generator.state = row["exploration_rng"]
        self.sampling.bit_generator.state = row["sampling_rng"]
        for k in ("steps", "updates", "random_actions", "syncs"):
            setattr(self, k, row[k])
