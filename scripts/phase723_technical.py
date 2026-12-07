"""Separated new-seed games, independent update checks and measured cost gate inputs."""

import copy
import time

import numpy as np
import torch

from learning_2048.afterstate.game import Game
from learning_2048.afterstate.training import input_features
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase712_replay import replay
from scripts.phase719_learning import FastLocalLearner
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT, RUN, phase_seconds, research_seconds
from scripts.phase723_learning import Learner, predict, search

ACTIVE = {}


def guard():
    if research_seconds() >= 1650 or phase_seconds() >= 6500:
        raise RuntimeError("Technical safe cutoff")


def same(a, b):
    assert a.raw() == b.raw()
    if a.target is not None:
        assert a.target.weights() == b.target.weights()
        sa, sb = a.optimizer.state_dict(), b.optimizer.state_dict()
        for k in sa["state"]:
            for field in sa["state"][k]:
                assert torch.equal(sa["state"][k][field], sb["state"][k][field])
        assert np.array_equal(a.replay.data, b.replay.data)
    assert a.exploration.bit_generator.state == b.exploration.bit_generator.state
    assert a.sampling.bit_generator.state == b.sampling.bit_generator.state


def manual_ids(boards):
    return np.array(
        [
            [sum(min(15, int(b[int(cell)])) * 16**j for j, cell in enumerate(p)) for p in PATTERNS]
            for b in boards
        ],
        np.int64,
    )


def tuple_adam_reference(learner, sample, reference, step):
    w, m, v = reference
    boards, reward, mask = __import__(
        "learning_2048.afterstate.search", fromlist=["next_choices"]
    ).next_choices(sample[:, 1])
    ids = manual_ids(boards[mask])
    target_w = learner.target.weight.detach().numpy()
    leaf = torch.from_numpy(target_w.copy())[torch.arange(17), torch.from_numpy(ids)].sum(dim=1)
    qs = torch.full(mask.shape, -torch.inf)
    qs[torch.from_numpy(mask)] = leaf + torch.from_numpy(reward[mask].astype(np.float32) / 1024)
    target = torch.where(torch.from_numpy(mask.any(axis=1)), qs.max(dim=1).values, 0).numpy()
    ids = manual_ids(sample[:, 0])
    value = torch.from_numpy(w)[torch.arange(17), torch.from_numpy(ids)].sum(dim=1).numpy()
    gradient = np.zeros_like(w)
    derivative = np.clip(value - target, -1, 1) / len(sample)
    for p in range(17):
        np.add.at(gradient[p], ids[:, p], derivative)
    m *= 0.9
    m += 0.1 * gradient
    v *= 0.999
    v += 0.001 * gradient**2
    w -= 0.001 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return float(np.max(abs(w - learner.online.weight.detach().numpy())))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = read(ROOT / "plan.json")
    report = {}
    # Small analytic normalized-semigradient example: value=2*x+y, TD=3.
    assert np.allclose(0.1 * 3 * np.array([2.0, 1.0]) / 5, [0.12, 0.06])
    for s in plan["technical_specs"]:
        s = {**s, "game_seeds": read(ROOT / "technical-amendment.json")["game_seeds"]}
        learner = Learner(s, plan)
        initial = learner.raw()
        paired = {
            **s,
            "cell": {"A": "B", "B": "A", "C": "D", "D": "C"}[s["cell"]],
            "replay": not s["replay"],
        }
        assert Learner(paired, plan).raw() == initial
        ref = FastLocalLearner(s, plan) if s["cell"] == "A" else None
        adamref = None
        if s["cell"] == "C":
            w = learner.online.weight.detach().numpy().copy()
            adamref = (w, np.zeros_like(w), np.zeros_like(w))
        cpu = time.process_time()
        wall = time.perf_counter()
        update_times = []
        game_times = []
        timings = []
        transitions = []
        checks = {
            "initial_pairing": True,
            "analytic_online": True,
            "resumed_transitions": 0,
            "A_reference_updates": 0,
            "C_reference_updates": 0,
            "C_reference_max_error": 0.0,
            "online_reference_max_error": 0.0,
            "terminal_targets": 0,
        }
        resumed = None
        resume_done = False
        old_records = list(Store(RUN / "technical" / s["id"] / "games").iter_records())
        for record_index, (_, saved) in enumerate(old_records):
            assert saved["game"]["seed"] == s["game_seeds"][record_index]
            pre, after, _, tape, _ = replay(saved["game"], 12000)
            for i, (a, post) in enumerate(zip(after, pre[1:], strict=True)):
                assert learner.act(candidates(pre[i])) == int(tape[i] & 3)
                t = time.perf_counter()
                row = learner.observe(a, post)
                if row is not None:
                    update_times.append(time.perf_counter() - t)
                if ref is not None and checks["A_reference_updates"] < 3:
                    rr = ref.observe(a, post)
                    if rr is not None:
                        assert ref.online.weights() == learner.raw()
                        checks["A_reference_updates"] += 1
                if len(transitions) < 1100:
                    transitions.append((a.copy(), post.copy()))
        for slot, seed in enumerate(s["game_seeds"]):
            if slot < len(old_records):
                continue
            if seed in read(ROOT / "technical-recovery-policy.json")["discarded_unsealed_seeds"]:
                continue
            game = Game(seed, 12000)
            ACTIVE.update(learner=learner, game=game, spec=s, slot=slot)
            before = time.perf_counter()
            while not game.done:
                guard()
                ch = candidates(game.board)
                action = learner.act(ch)
                if resumed is not None:
                    assert resumed.act(ch) == action
                after, _ = game.apply(action, ch)
                post = game.board
                if len(transitions) < 1100:
                    transitions.append((after.copy(), post.copy()))
                sample = None
                if (
                    adamref is not None
                    and learner.updates < 3
                    and (learner.steps + 1) % 16 == 0
                    and min(50000, learner.steps + 1) >= 1024
                ):
                    rng = np.random.default_rng()
                    rng.bit_generator.state = copy.deepcopy(learner.sampling.bit_generator.state)
                    size = min(50000, learner.steps + 1)
                    idx = rng.choice(size, 128, replace=False)
                    data = learner.replay.data[:size].copy()
                    data[learner.replay.cursor] = [after, post]
                    sample = data[idx]
                oldraw = learner.raw() if learner.updates == 0 and not s["replay"] else None
                t = time.perf_counter()
                row = learner.observe(after, post)
                elapsed = time.perf_counter() - t
                if row is not None:
                    update_times.append(elapsed)
                    if not candidates(post)[2].any():
                        if s["replay"]:
                            assert float(learner.targets(learner.target, post[None])[0]) == 0
                        else:
                            assert row["target"] == 0
                        checks["terminal_targets"] += 1
                if ref is not None and checks["A_reference_updates"] < 3:
                    old = ref.observe(after, post)
                    if old is not None:
                        assert ref.online.weights() == learner.raw()
                        assert ref.target.weights() == learner.target.weights()
                        checks["A_reference_updates"] += 1
                if sample is not None:
                    error = tuple_adam_reference(learner, sample, adamref, learner.updates)
                    checks["C_reference_max_error"] = max(checks["C_reference_max_error"], error)
                    assert error < 2e-6
                    state = learner.optimizer.state[learner.online.weight]
                    assert np.allclose(state["exp_avg"].numpy(), adamref[1], atol=2e-7)
                    assert np.allclose(state["exp_avg_sq"].numpy(), adamref[2], atol=2e-8)
                    checks["C_reference_updates"] += 1
                if oldraw is not None:
                    oldnet = learner.cls(oldraw)
                    value = oldnet(input_features(after[None]))
                    target = learner.targets(oldnet, post[None])
                    value.sum().backward()
                    norm = sum(float(p.grad.square().sum()) for p in oldnet.parameters())
                    scale = 0.1 * float((target - value).detach()[0]) / norm
                    with torch.no_grad():
                        for p in oldnet.parameters():
                            p.add_(p.grad, alpha=scale)
                    expected = np.frombuffer(oldnet.weights(), np.float32)
                    actual = np.frombuffer(learner.raw(), np.float32)
                    error = float(np.max(abs(expected - actual)))
                    checks["online_reference_max_error"] = error
                    assert error < 2e-7
                if resumed is not None:
                    resumed.observe(after, post)
                    same(learner, resumed)
                    checks["resumed_transitions"] += 1
                    if checks["resumed_transitions"] == 32:
                        resumed = None
                if not resume_done and learner.updates >= 3:
                    snapshot = learner.snapshot()
                    resumed = Learner(s, plan)
                    resumed.restore(snapshot)
                    restored_game = Game.restore(game.snapshot())
                    assert restored_game.snapshot() == game.snapshot()
                    same(learner, resumed)
                    resume_done = True
            game_times.append(time.perf_counter() - before)
            Store(RUN / "technical" / s["id"] / "games").save(
                slot, 0, {"id": f"{s['id']}-{slot}", "game": game.record(s["id"], slot)}
            )
        assert checks["resumed_transitions"] == 32
        if ref is not None:
            assert checks["A_reference_updates"] == 3
        if adamref is not None:
            assert checks["C_reference_updates"] == 3
        weights = learner.raw()
        assert np.isfinite(np.frombuffer(weights, np.float32)).all()
        # Fixed saved technical boards, no extra gameplay, same pure2-step implementation.
        for _after, post in transitions[:32]:
            ch = candidates(post)
            if not ch[2].any():
                continue
            search(ch, weights, s["table"], 2)
            t = time.perf_counter()
            q, _, _ = search(ch, weights, s["table"], 2)
            timings.append(time.perf_counter() - t)
            assert np.isfinite(q[ch[2]]).all()
        snap = learner.snapshot()
        invalid = np.frombuffer(weights, np.float32).copy()
        invalid.fill(np.nan)
        try:
            predict(
                np.array([transitions[0][0]]),
                invalid.reshape(17, 65536) if s["table"] else invalid.tobytes(),
                s["table"],
            )
        except FloatingPointError:
            checks["nonfinite_detected"] = True
        else:
            raise AssertionError("Nonfinite prediction accepted")
        report[s["cell"]] = {
            "games": len(list(Store(RUN / "technical" / s["id"] / "games").iter_records())),
            "moves": learner.steps,
            "updates": learner.updates,
            "cpu_seconds": time.process_time() - cpu,
            "seconds": time.perf_counter() - wall,
            "game_seconds": game_times,
            "update_seconds_mean": float(np.mean(update_times)),
            "update_seconds_p95": float(np.percentile(update_times, 95)),
            "evaluation_decision_seconds_mean": float(np.mean(timings)),
            "checkpoint_bytes": len(__import__("json").dumps(snap).encode()),
            "parameters": len(weights) // 4,
            "weights_bytes": len(weights),
            "optimizer_bytes": sum(
                v.numel() * v.element_size()
                for state in learner.optimizer.state.values()
                for v in state.values()
                if torch.is_tensor(v)
            )
            if learner.optimizer
            else 0,
            "checks": checks,
        }
        print(s["cell"], report[s["cell"]], flush=True)
    write_json(ROOT / "technical.json", report)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if ACTIVE:
            store = Store(RUN / "technical-recovery")
            n = len(list(store.iter_records()))
            store.save(
                n,
                0,
                {
                    "id": f"recovery-{n}",
                    "error": repr(exc),
                    "learner": ACTIVE["learner"].snapshot(),
                    "game": ACTIVE["game"].snapshot(),
                    "spec": ACTIVE["spec"],
                    "slot": ACTIVE["slot"],
                },
            )
        raise
