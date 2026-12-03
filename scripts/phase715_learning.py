"""Continue the frozen Phase 7.13 learner with a batch-local exact TD reuse."""

import time
from pathlib import Path

import numpy as np
import torch

from learning_2048.afterstate.game import Game, unbinary
from learning_2048.afterstate.training import (
    check_values,
    distribution,
    input_features,
    target_values,
)
from learning_2048.afterstate.value import checksum
from learning_2048_phase6.kernel import candidates
from scripts.phase613r_store import Store, encode, sha
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, model_record, seal
from scripts.phase713_learning import BehaviorLearner
from scripts.phase714_td import targets as baseline_targets
from scripts.phase715_td import targets


class OptimizedLearner(BehaviorLearner):
    def __init__(self, spec, plan):
        super().__init__(spec, plan)
        self.td_depth = spec["td_depth"]
        self.use_reference = spec.get("reference_backend", False)
        self.trace_targets = spec.get("trace_targets", False)
        self.target_ns = self.update_ns = 0
        if self.td_depth not in (1, 2):
            raise ValueError("Unsupported TD depth")

    def gradient(self, sample):
        started = time.perf_counter_ns()
        if self.td_depth == 1:
            wanted = target_values(self.target, sample[:, 1])
            branches = leaves = None
        else:
            backup = baseline_targets if self.use_reference else targets
            wanted, branches, leaves = backup(self.target, sample[:, 1])
        self.target_ns += time.perf_counter_ns() - started
        predicted = self.online(input_features(sample[:, 0]))
        check_values(predicted)
        loss = torch.nn.functional.huber_loss(predicted, wanted, delta=1.0)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite afterstate loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(
            torch.stack([parameter.grad.norm() for parameter in self.online.parameters()]).norm()
        )
        if not np.isfinite(gradient) or gradient > self.plan["gradient_bound"]:
            raise FloatingPointError("Non-finite or extreme afterstate gradient")
        self.optimizer.step()
        self.updates += 1
        for parameter in self.online.parameters():
            if not torch.isfinite(parameter).all():
                raise FloatingPointError("Non-finite updated weights")
        if self.updates % self.plan["sync_every"] == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.syncs += 1
        self.update_ns += time.perf_counter_ns() - started
        return {
            "step": self.steps,
            "update": self.updates,
            "loss": float(loss.detach()),
            "td_abs": float((wanted - predicted.detach()).abs().mean()),
            "value": distribution(predicted),
            "target": distribution(wanted),
            "gradient_l2": gradient,
            "negative_values": int(torch.count_nonzero(predicted < 0)),
            "negative_targets": int(torch.count_nonzero(wanted < 0)),
            "branches": branches,
            "leaves": leaves,
            **({"target_vector": wanted.tolist()} if self.trace_targets else {}),
        }

    def observe(self, after, spawned):
        self.replay.append(after, spawned)
        self.steps += 1
        if self.steps % self.plan["update_every"] or self.replay.size < self.plan["warmup"]:
            return None
        return self.gradient(self.replay.sample(self.sampling, self.plan["batch"]))


def continue_training(root, plan, spec, source, parent, guard, *, hook=None):
    identity = checkpoint_identity(plan, spec, source)
    learner = OptimizedLearner(spec, plan)
    learner.restore(parent["learner"])
    learner.initial = unbinary(parent["learner"]["online"])
    starting_steps, starting_updates, starting_syncs, starting_random = (
        learner.steps,
        learner.updates,
        learner.syncs,
        learner.random_actions,
    )
    seal(
        root / "origin",
        0,
        {
            "id": f"{spec['id']}-origin",
            "identity": identity,
            "parent_sha256": spec["parent_sha256"],
            "learner_state_sha256": sha(encode(parent["learner"])),
            "td_depth": learner.td_depth,
            "budget_epoch": guard.epoch,
        },
    )
    schedule = spec["game_seeds"]
    completed = serial = action_ns = active_ns = save_ns = 0
    game = None
    games, updates = [], []
    started = time.perf_counter()
    carried_seconds = 0.0
    seal(root / "models", 0, model_record(learner.initial, spec["id"], "initial", identity))
    previous = None
    for ref, row in checkpoint_rows(root, identity):
        require(
            row["td_depth"] == learner.td_depth and row["parent_sha256"] == spec["parent_sha256"],
            "Continuation changed",
        )
        previous = row
        serial = ref["index"] + 1
    if previous is not None:
        learner.restore(previous["learner"])
        learner.replay.load_counters(previous["batch_tiles"])
        learner.target_ns = previous["target_ns"]
        learner.update_ns = previous["update_ns"]
        completed = previous["complete_games"]
        carried_seconds = previous["cumulative_train_seconds"]
        action_ns, active_ns, save_ns = (
            previous[k] for k in ("action_ns", "active_action_ns", "save_ns")
        )
        if previous["active"] is not None:
            game = Game.restore(previous["active"])
            require(game.seed == schedule[completed] and not game.done, "Invalid active game")

    def save():
        nonlocal serial, save_ns
        before = time.perf_counter_ns()
        Store(root / "checkpoints").save(
            serial,
            0,
            {
                "schema_version": 1,
                "id": f"{spec['id']}-checkpoint-{serial}",
                "identity": identity,
                "behavior_depth": learner.depth,
                "td_depth": learner.td_depth,
                "parent_sha256": spec["parent_sha256"],
                "target_ns": learner.target_ns,
                "update_ns": learner.update_ns,
                "complete_games": completed,
                "active": game.snapshot() if game else None,
                "learner": learner.snapshot(),
                "weight_l2_from_initial": learner.weight_distance(),
                "games": games,
                "updates": updates,
                "batch_tiles": learner.replay.counters(),
                "action_ns": action_ns,
                "active_action_ns": active_ns,
                "save_ns": save_ns,
                "cumulative_train_seconds": carried_seconds + time.perf_counter() - started,
            },
        )
        save_ns += time.perf_counter_ns() - before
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
                start = time.perf_counter_ns()
                action = learner.act(choices)
                cost = time.perf_counter_ns() - start
                action_ns += cost
                active_ns += cost
                after, choices = game.apply(action, choices)
                update = learner.observe(after, game.board)
                if update is not None:
                    updates.append(update)
            games.append(
                {
                    "game": game.record(spec["id"], completed),
                    "cumulative_steps": learner.steps,
                    "updates": learner.updates - starting_updates,
                    "random_actions": learner.random_actions - starting_random,
                    "buffer_size": learner.replay.size,
                    "syncs": learner.syncs - starting_syncs,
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
                        f"{spec['id']} games={completed}/{len(schedule)} steps={learner.steps}"
                        f" updates={learner.updates}",
                        flush=True,
                    )
    except StopRequested:
        if game is not None or games:
            save()
        raise
    final = model_record(learner.online.weights(), spec["id"], "final", identity)
    seal(root / "models", 1, final)
    return {
        "games": completed,
        "steps": learner.steps - starting_steps,
        "updates": learner.updates - starting_updates,
        "syncs": learner.syncs - starting_syncs,
        "random_actions": learner.random_actions - starting_random,
        "seconds": carried_seconds + time.perf_counter() - started,
        "action_seconds": action_ns / 1e9,
        "target_seconds": learner.target_ns / 1e9,
        "update_seconds": learner.update_ns / 1e9,
        "checkpoint_seconds_measured": save_ns / 1e9,
        "bytes": sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file()),
        "initial_sha256": checksum(learner.initial),
        "final_sha256": final["sha256"],
    }
