"""Paired architecture learning using the frozen one-move TD update."""

import io
import time

import numpy as np
import torch
from torch import nn

from learning_2048.afterstate import local_value
from learning_2048.afterstate.game import Game, neural, unbinary
from learning_2048.afterstate.search import SCALE, choose, next_choices, spawn_tree
from learning_2048.afterstate.training import Learner, Replay
from learning_2048.afterstate.value import checksum
from learning_2048.afterstate.value import unpack as unpack_mlp
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.phase613r_store import Store
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, model_record, seal


class LocalNetwork(nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.layers = nn.ParameterList(
            nn.Parameter(torch.from_numpy(a.copy())) for a in local_value.unpack(raw)
        )
        self.register_buffer("patterns", torch.from_numpy(local_value.PATTERNS.copy()), False)
        self.register_buffer("cells", torch.arange(16) * 18, False)
        self.register_buffer("offsets", torch.arange(4) * 18, False)

    def local_features(self, active):
        w1, b1 = self.layers[:2]
        local_ids = (active - self.cells)[:, self.patterns] + self.offsets
        return torch.tanh(w1[local_ids].sum(dim=2) + b1)

    def forward(self, active):
        w2, b2, w3, b3 = self.layers[2:]
        hidden = torch.tanh(self.local_features(active).flatten(1) @ w2 + b2)
        return (hidden @ w3 + b3).squeeze(1)

    def arrays(self):
        return tuple(p.detach().numpy() for p in self.layers)

    def weights(self):
        return local_value.pack(self.arrays())


def local_search(choices, parameters, depth):
    after, reward, legal = choices
    q = np.full(4, -np.inf)
    if depth == 1:
        if legal.any():
            q[legal] = reward[legal] / SCALE + local_value.predict(after[legal], parameters)
        return q, 1, int(legal.sum())
    if depth != 2:
        raise ValueError("Unsupported search depth")
    spawned, roots, probabilities = spawn_tree(after, legal)
    if not len(spawned):
        return q, 1, 0
    leaves, gains, mask = next_choices(spawned)
    values = np.full(mask.shape, -np.inf)
    count = int(mask.sum())
    if count:
        values[mask] = gains[mask] / SCALE + local_value.predict(leaves[mask], parameters)
    best = np.where(mask.any(axis=1), values.max(axis=1), 0)
    expected = np.bincount(roots, weights=probabilities * best, minlength=4)
    q[legal] = reward[legal] / SCALE + expected[legal]
    return q, 1 + len(spawned), count


def policy(architecture, params, depth):
    if architecture == "mlp":
        return neural(params, depth)
    if architecture != "local":
        raise ValueError(architecture)

    def decide(_board, choices, _rng):
        q, nodes, leaves = local_search(choices, params, depth)
        return choose(q, choices[2]), nodes, leaves

    return decide


class LocalLearner(Learner):
    def __init__(self, lineage, plan):
        self.plan = plan
        self.initial = local_value.initialize(lineage["initialization_seed"])
        self.online = LocalNetwork(self.initial)
        self.target = LocalNetwork(self.initial).requires_grad_(False).eval()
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
        return choose(local_search(choices, self.parameters, 1)[0], legal)

    def restore(self, row):
        for key, net in (("online", self.online), ("target", self.target)):
            net.load_state_dict(LocalNetwork(unbinary(row[key])).state_dict())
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

    @torch.no_grad()
    def diagnostics(self):
        initial = local_value.unpack(self.initial)
        norms = [
            float(np.linalg.norm(a.astype(np.float64) - b))
            for a, b in zip(self.parameters, initial, strict=True)
        ]
        count = min(self.replay.size, 512)
        # Fixed evenly spaced FIFO storage slots do not consume any experiment RNG.
        slots = np.linspace(0, self.replay.size - 1, count, dtype=np.int64)
        boards = self.replay.data[slots, 0]
        hidden = np.tanh(local_value.first_layer(boards, *self.parameters[:2]))
        return (
            {
                "parameter_l2": norms,
                "sample_boards": count,
                "activation_distribution": [
                    float(f(hidden)) for f in (np.mean, np.std, np.min, np.max)
                ],
                "saturated_abs_ge_0_95": float(np.mean(np.abs(hidden) >= 0.95)),
                "saturation_by_pattern": np.mean(np.abs(hidden) >= 0.95, axis=(0, 2)).tolist(),
            }
            if count
            else {"parameter_l2": norms, "sample_boards": 0}
        )


def train(root, plan, spec, source, guard, *, hook=None):
    identity = checkpoint_identity(plan, spec, source)
    architecture = spec["architecture"]
    learner = {"mlp": Learner, "local": LocalLearner}[architecture](spec, plan)
    name, schedule = spec["id"], spec["game_seeds"]
    completed = serial = action_ns = active_ns = update_ns = 0
    started = time.perf_counter()
    carried = 0.0
    game = None
    games, updates = [], []
    initial = {
        **model_record(learner.initial, name, "initial", identity),
        "architecture": architecture,
    }
    seal(root / "models", 0, initial)
    previous = None
    for ref, row in checkpoint_rows(root, identity):
        require(row["architecture"] == architecture, "Checkpoint architecture differs")
        previous = row
        serial = ref["index"] + 1
    if previous is not None:
        learner.restore(previous["learner"])
        completed = previous["complete_games"]
        carried = previous["train_seconds"]
        action_ns, active_ns, update_ns = (
            previous[k] for k in ("action_ns", "active_action_ns", "update_ns")
        )
        if previous["active"] is not None:
            game = Game.restore(previous["active"])
            require(game.seed == schedule[completed] and not game.done, "Invalid active game")

    def save():
        nonlocal serial
        local = learner.diagnostics() if architecture == "local" else None
        Store(root / "checkpoints").save(
            serial,
            0,
            {
                "schema_version": 1,
                "identity": identity,
                "id": f"{name}-checkpoint-{serial}",
                "architecture": architecture,
                "complete_games": completed,
                "games": games,
                "updates": updates,
                "learner": learner.snapshot(),
                "active": game.snapshot() if game else None,
                "local_diagnostics": local,
                "weight_l2_from_initial": learner.weight_distance(),
                "action_ns": action_ns,
                "active_action_ns": active_ns,
                "update_ns": update_ns,
                "train_seconds": carried + time.perf_counter() - started,
                "research_seconds": guard.research_seconds
                if hasattr(guard, "research_seconds")
                else None,
            },
        )
        serial += 1
        games.clear()
        updates.clear()

    try:
        while completed < len(schedule):
            guard()
            if game is None:
                game = Game(schedule[completed], plan["step_cap"])
            choices = candidates(game.board)
            while not game.done:
                if len(game.tape) % 128 == 0:
                    guard()
                if hook is not None:
                    hook(completed, game, learner)
                before = time.perf_counter_ns()
                action = learner.act(choices)
                elapsed = time.perf_counter_ns() - before
                action_ns += elapsed
                active_ns += elapsed
                after, choices = game.apply(action, choices)
                before = time.perf_counter_ns()
                update = learner.observe(after, game.board)
                if update is not None:
                    elapsed = time.perf_counter_ns() - before
                    update_ns += elapsed
                    updates.append({**update, "elapsed_ns": elapsed})
            games.append(
                {
                    "game": game.record(name, completed),
                    "cumulative_steps": learner.steps,
                    "updates": learner.updates,
                    "syncs": learner.syncs,
                    "random_actions": learner.random_actions,
                    "buffer_size": learner.replay.size,
                    "action_ns": active_ns,
                }
            )
            completed += 1
            game = None
            active_ns = 0
            if completed % plan["checkpoint_games"] == 0 or completed == len(schedule):
                save()
                if completed % 100 == 0 or completed == len(schedule):
                    print(
                        f"{name}: {completed}/{len(schedule)} games, {learner.steps} moves",
                        flush=True,
                    )
    except StopRequested:
        if game is not None or games:
            save()
        raise
    final = {
        **model_record(learner.online.weights(), name, "final", identity),
        "architecture": architecture,
    }
    seal(root / "models", 1, final)
    return {
        "games": completed,
        "steps": learner.steps,
        "updates": learner.updates,
        "syncs": learner.syncs,
        "random_actions": learner.random_actions,
        "seconds": carried + time.perf_counter() - started,
        "action_seconds": action_ns / 1e9,
        "update_seconds": update_ns / 1e9,
        "initial_sha256": initial["sha256"],
        "final_sha256": final["sha256"],
    }


def final_parameters(root, plan, spec, source):
    name, architecture = spec["id"], spec["architecture"]
    row = pair(root / name / "models", 1, 0)
    raw = unbinary(row["weights"])
    require(
        row["identity"] == checkpoint_identity(plan, spec, source)
        and row["architecture"] == architecture
        and row["id"] == f"{name}-final"
        and checksum(raw) == row["sha256"],
        "Frozen architecture or weight identity differs",
    )
    unpack = {"mlp": unpack_mlp, "local": local_value.unpack}[architecture]
    return unpack(raw), row["sha256"]
