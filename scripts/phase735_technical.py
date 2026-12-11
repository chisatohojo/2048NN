"""Independent scalar reference, real-trajectory resume and disjoint timing probes."""

import copy
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import Learner
from scripts.phase731_stability import Monitor
from scripts.phase735_experiment import learner, parents, restored, tape_record, verify_tape
from scripts.phase735_guard import ROOT, RUN


def reference(queue, w, board, reward, terminal, index):
    queue.append((board.copy(), reward, index))
    targets = []
    while queue and (terminal or len(queue) > 5):
        window = queue[:6]

        def codes(b):
            return [sum(min(15, int(b[j])) * 16**k for k, j in enumerate(p)) for p in PATTERNS]

        boot = 0.0 if terminal else sum(float(w[p, a]) for p, a in enumerate(codes(window[-1][0])))
        target = sum(r for _, r, _ in window[1:]) + boot
        ids = codes(window[0][0])
        value = sum(float(w[p, a]) for p, a in enumerate(ids))
        for p, a in enumerate(ids):
            w[p, a] = w[p, a] + 0.1 * (target - value) / 17
        targets.append((window[0][2], target, value, boot))
        queue.pop(0)
    return targets


def unit_checks(parent):
    agent, _ = learner(parent, "B")
    initial = agent.snapshot()
    rng = np.random.default_rng(read(ROOT / "registration.json")["blocks"]["0"]["technical"] + 9000)
    cases = 0
    for length, terminal in [(n, True) for n in range(1, 10)] + [(13, False)]:
        agent.restore(initial)
        w = agent.online.weight.detach().numpy().copy()
        queue = []
        origin = agent.steps
        for i in range(length):
            # Repeated addresses also test ordered updates and distinct experience IDs.
            board = rng.integers(0, 12, 16, dtype=np.int8) if i % 2 else np.zeros(16, np.int8)
            reward = float(1000 if i == 0 else i) / 1024
            end = terminal and i == length - 1
            actual = agent.observe_real(board, reward, end)
            expected = reference(queue, w, board, reward, end, origin + i + 1)
            assert [
                (r["experience_step"], r["target"], r["value"], r["bootstrap"]) for r in actual
            ] == expected
            assert agent.raw() == w.tobytes()
            assert all(r["future_real_rewards"] <= 5 for r in actual)
            cases += len(actual)
        assert len(agent.delayed_queue) == (0 if terminal else 5)
        snap = agent.snapshot()
        agent.restore(snap)
        assert agent.snapshot()["delayed_queue"] == snap["delayed_queue"]
    return cases


def resume_check(parent, seed, label="technical-resume"):
    a, _ = learner(parent, "B")
    game = Game(seed, 12000)
    initial = copy.deepcopy(game.rng.bit_generator.state)

    def advance(n):
        rows = []
        for _ in range(n):
            assert not game.done
            ch = candidates(game.board)
            action = a.act(ch)
            after, _ = game.apply(action, ch)
            rows.extend(
                a.observe_real(after, ch[1][action] / 1024, not candidates(game.board)[2].any())
            )
        return rows

    advance(7)
    saved, snapshot = copy.deepcopy(game.snapshot()), a.snapshot()
    assert len(snapshot["delayed_queue"]) == 5
    path = RUN / (label + "-checkpoint")
    ref = Store(path).save(0, 0, {"id": "disk-resume", "game": saved, "learner": snapshot})
    expected = advance(11)
    raw, finish = a.raw(), game.snapshot()
    disk = read(path / ref["data"])
    a.restore(disk["learner"])
    game = restored(disk["game"])
    assert advance(11) == expected, "Restored TD records differ"
    assert a.raw() == raw, "Restored weights differ"
    assert game.snapshot() == finish, "Restored game state differs"
    record = {
        "id": "resume",
        "game": tape_record(game, "technical-resume", 0),
        "initial_environment_rng": initial,
    }
    assert record["game"]["end_reason"] == "transition_budget"
    verify_tape(record)
    Store(RUN / label).save(0, 0, record)
    return {
        "unique_transitions": 18,
        "repeated_technical_transitions_for_resume_check": 11,
        "saved_queue": 5,
        "exact": True,
    }


def benchmark(parent, arm, seed):
    model, origin = learner(parent, arm)
    original = (
        Learner(origin["learner"]["spec"], read("artifacts/phase723/plan.json"))
        if arm == "A"
        else None
    )
    if original:
        original.restore(origin["learner"])
    folder = RUN / "technical-benchmark" / arm
    monitor = Monitor(folder, read(ROOT / "registration.json")["stability"], copy.deepcopy(origin))
    cpu, wall = time.process_time(), time.perf_counter()
    total = episodes = 0
    model_origin = model.updates
    error_values = []
    while total < 16384:
        g = Game(seed + episodes, 12000)
        initial = copy.deepcopy(g.rng.bit_generator.state)
        while not g.done and total < 16384:
            ch = candidates(g.board)
            action = model.act(ch)
            if original and total < 128:
                assert original.act(ch) == action
            after, _ = g.apply(action, ch)
            if arm == "B":
                rows = model.observe_real(
                    after, ch[1][action] / 1024, not candidates(g.board)[2].any()
                )
            else:
                rows = [model.observe(after, g.board)]
                if original and total < 128:
                    assert (
                        original.observe(after, g.board) == rows[0]
                        and original.raw() == model.raw()
                    )
            for r in rows:
                monitor.observe(r, model.online.weight.detach().numpy())
                error_values.append(r["td_abs"])
            total += 1
        record = {
            "id": f"bench-{episodes}",
            "game": tape_record(g, f"technical-{arm}", episodes),
            "initial_environment_rng": initial,
        }
        verify_tape(record)
        Store(folder / "games").save(episodes, 0, record)
        episodes += 1
    monitor.block(model.updates, model.online.weight.detach().numpy())
    assert model.steps - origin["learner"]["steps"] == total == 16384
    assert model.updates - model_origin + len(getattr(model, "delayed_queue", [])) == total
    return {
        "transitions": total,
        "episodes": episodes,
        "updates": model.updates - model_origin,
        "queue": len(getattr(model, "delayed_queue", [])),
        "cpu_seconds": time.process_time() - cpu,
        "seconds": time.perf_counter() - wall,
        "rss": psutil.Process().memory_info().rss,
        "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
        "mean_abs_TD": float(np.mean(error_values)),
        "warnings": monitor.state["warnings"],
        "stopped": monitor.state["stopped"],
    }


def main():
    p = parents()[0]
    seed = read(ROOT / "registration.json")["blocks"]["0"]["technical"]
    unit = unit_checks(p)
    resume = resume_check(p, seed + 8000)
    benches = {a: benchmark(p, a, seed + i * 1000) for i, a in enumerate(("A", "B"))}
    assert sha(Path(p["checkpoint_path"]).read_bytes()) == p["checkpoint_sha256"]
    write_json(
        ROOT / "technical-audit.json",
        {
            "passed": True,
            "scalar_reference_updates": unit,
            "resume": resume,
            "benchmarks": benches,
            "A_exact_original_compatibility_transitions": 128,
            "terminal_horizons_verified": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "preupdate_bootstrap": True,
            "current_reward_excluded": True,
            "formal_transitions": 0,
            "source_checkpoint_unchanged": True,
            "technical_seed_ranges": {
                "A": [seed, seed + benches["A"]["episodes"]],
                "B": [seed + 1000, seed + 1000 + benches["B"]["episodes"]],
                "resume": seed + 8000,
                "synthetic": seed + 9000,
            },
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
