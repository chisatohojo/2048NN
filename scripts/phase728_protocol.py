"""Register exact inherited targets, seed isolation and measured execution gate."""

# ruff: noqa: E501
import sys
import time
from bisect import bisect_left
from pathlib import Path

import numpy as np
import torch

from learning_2048.afterstate.game import Game
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import prior_generated_seeds
from scripts.phase720_config import read
from scripts.phase723_learning import Learner, search, tuple_predict
from scripts.phase728_guard import BASE, ROOT, RUN
from scripts.phase728_run import CollectionLearner

START = 2**127 + 728000000000


def register():
    old = read("artifacts/phase726/phase727-handoff.json")
    parents = [m for m in old["models"] if m["training_games"] == 3000]
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    files = set(Path("configs").glob("*.json"))
    for pattern in ("*seed*.json", "*plan*.json", "*handoff*.json", "registration.json"):
        files.update(p for p in Path("artifacts").rglob(pattern) if "phase728" not in p.parts)
    for p in files:
        history.update(nested_seeds(read(p)))
    for n in (717, 718, 719, 720):
        c = read(f"configs/phase{n}-plan.json")
        history.update(range(c["technical_seed_base"], c["technical_seed_base"] + 100000))
        for r in c.get("lineages", []):
            history.update(range(r["seed_base"], r["seed_base"] + 10000))
    specs = []
    for b, m in enumerate(parents):
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
        cp = read(m["checkpoint_path"])
        assert cp["complete_games"] == 3000 and cp["active"] is None
        m = {**m, "spec": cp["learner"]["spec"]}
        learner = Learner(m["spec"], read("artifacts/phase723/plan.json"))
        learner.restore(cp["learner"])
        assert sha(learner.raw()) == m["model_sha256"] and learner.steps == learner.updates
        write_json(
            ROOT / f"parent-addresses-{b}.json",
            {
                "hits_uint32_zlib": cp["address_hits"],
                "pattern_rank_counts": cp["pattern_rank_counts"],
                "steps": learner.steps,
            },
        )
        for depth, arm in ((1, "A"), (2, "B")):
            specs.append(
                {
                    "id": f"phase728-{arm}-{b}",
                    "block": b,
                    "arm": arm,
                    "depth": depth,
                    "parent": m,
                    "game_seeds": list(range(START + b * 1000000, START + b * 1000000 + 1000)),
                }
            )
    evaluation = list(range(START + 200000000, START + 200000200))
    tech = list(range(START + 900000000, START + 900000020))
    new = (
        {s for x in specs for s in x["game_seeds"]}
        | set(evaluation)
        | set(tech)
        | {START + 800000000}
    )
    assert len(new) == 3221 and not new & history
    ordered = sorted(new)
    for entry in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]:
        for lo, hi in entry["exact_recorded_intervals_inclusive"]:
            pos = bisect_left(ordered, lo)
            assert pos == len(ordered) or ordered[pos] > hi
    write_json(
        ROOT / "registration.json",
        {
            "baseline": BASE,
            "specs": specs,
            "learner_source_sha256": sha(Path("scripts/phase723_learning.py").read_bytes()),
            "training_games": 6000,
            "start_games": 3000,
            "finish_games": 4000,
            "evaluation_seeds": evaluation,
            "technical_seeds": tech,
            "bootstrap_seed": START + 800000000,
            "bootstrap_draws": 20000,
            "evaluation": {
                "models": 9,
                "games": 1800,
                "depth": 2,
                "epsilon": 0,
                "weight_updates": False,
                "step_cap": 12000,
            },
            "primary": "Paired mean merge-score B-A across same3 lineages",
            "secondary": [
                "A-parent",
                "B-parent",
                "arrivals2048/4096/8192",
                "high-tile experience",
                "CPU/inference mean/P95",
            ],
            "statistics": "20000 shared-seed paired percentile95%; independent3-lineage t(df2) reference95%; one primary; secondary descriptive unadjusted",
            "target": "For executed afterstate x and actual spawned board s: y=max_legal_a(r(s,a)/1024+V_w(after(s,a))), or0 ifterminal; delta=y-V_w(x); w[p,address(x,p)]+=0.1*delta/17 sequential FP32; both values before update",
            "target_policy": "Deterministic existing choose() tie for common1-step greedy maximum; scalar maximum is exactly inherited; independent of actual behavior action, no target RNG",
            "behavior": "A inherited1-step epsilon0.1; B existing2-step epsilon0.1; B off-policy1-step greedy TD, as is epsilon behavior in A",
            "rng": "Both restore identical parent exploration/sampling and global RNG states; per-game environment Generator uses paired new seeds; search and target consume no random numbers; branch/step draw consumption may diverge only through legal-action counts",
            "seed_audit": {
                "overlap": 0,
                "historical_files": len(files),
                "historical_values": len(history),
                "unique_training": 3000,
                "reserved_eval": 200,
                "reserved_technical": 20,
            },
            "safe_stop": {
                "research": 1650,
                "phase": 6500,
                "RSS": 950000000,
                "artifacts": 1800000000,
            },
        },
    )


def reference(ch, w):
    after, reward, legal = ch
    out = np.full(4, -np.inf)
    for a in np.flatnonzero(legal):
        board = after[a]
        empty = np.flatnonzero(board == 0)
        expect = 0.0
        for cell in empty:
            for rank, prob in ((1, 0.9), (2, 0.1)):
                post = board.copy()
                post[cell] = rank
                nxt = candidates(post)
                best = 0.0
                if nxt[2].any():
                    best = max(
                        float(nxt[1][b]) / 1024 + float(tuple_predict(nxt[0][b : b + 1], w)[0])
                        for b in np.flatnonzero(nxt[2])
                    )
                expect += prob / len(empty) * best
        out[a] = reward[a] / 1024 + expect
    return out


def technical():
    reg = read(ROOT / "registration.json")
    plan = read("artifacts/phase723/plan.json")
    rows = []
    refs = 0
    for i, spec in enumerate(reg["specs"]):
        saved = Store(RUN / "technical").load()
        if i < len(saved):
            rows.append(saved[i][1])
            continue
        cp = read(spec["parent"]["checkpoint_path"])
        learner = CollectionLearner(spec["parent"]["spec"], plan)
        learner.depth = spec["depth"]
        learner.restore(cp["learner"])
        stock = Learner(spec["parent"]["spec"], plan)
        stock.restore(cp["learner"])
        seed = reg["technical_seeds"][i]
        g = Game(seed, 12000)
        cpu, wall = time.process_time(), time.perf_counter()
        search_s = update_s = 0.0
        while not g.done:
            ch = candidates(g.board)
            rng = learner.exploration.bit_generator.state.copy()
            env = g.rng.bit_generator.state.copy()
            if len(g.tape) < 2:
                w = learner.online.weight.detach().numpy()
                q = search(ch, w, True, 2)[0]
                expected = reference(ch, w)
                assert np.allclose(q[ch[2]], expected[ch[2]], rtol=1e-12, atol=1e-12)
                refs += 1
                assert (
                    learner.exploration.bit_generator.state == rng
                    and g.rng.bit_generator.state == env
                )
            t = time.perf_counter()
            a = learner.act(ch)
            search_s += time.perf_counter() - t
            if spec["depth"] == 1:
                assert a == stock.act(ch)
            after, _ = g.apply(a, ch)
            t = time.perf_counter()
            row = learner.observe(after, g.board)
            update_s += time.perf_counter() - t
            if spec["depth"] == 1:
                assert row == stock.observe(after, g.board) and learner.raw() == stock.raw()
            if len(g.tape) == 32:
                restored = CollectionLearner(learner.spec, plan)
                restored.depth = learner.depth
                restored.restore(learner.snapshot())
                assert restored.raw() == learner.raw()
                rg = Game.restore(g.snapshot())
                rc = candidates(rg.board)
                ac = restored.act(rc)
                # Compare next behavior, target/update and environment on independent copies.
                mirror = CollectionLearner(learner.spec, plan)
                mirror.depth = learner.depth
                mirror.restore(learner.snapshot())
                mg = Game.restore(g.snapshot())
                mc = candidates(mg.board)
                ma = mirror.act(mc)
                assert ac == ma
                aa, _ = rg.apply(ac, rc)
                bb, _ = mg.apply(ma, mc)
                assert restored.observe(aa, rg.board) == mirror.observe(bb, mg.board)
                assert restored.raw() == mirror.raw() and rg.snapshot() == mg.snapshot()
        elapsed = time.perf_counter() - wall
        Store(RUN / "technical").save(
            i,
            0,
            {
                "id": f"technical-{i}",
                "game": g.record(spec["id"], i),
                "depth": spec["depth"],
                "steps": len(g.tape),
                "cpu_seconds": time.process_time() - cpu,
                "wall_seconds": elapsed,
                "behavior_seconds": search_s,
                "TD_seconds": update_s,
            },
        )
        rows.append(
            {
                "depth": spec["depth"],
                "steps": len(g.tape),
                "cpu_seconds": time.process_time() - cpu,
                "wall_seconds": elapsed,
                "behavior_seconds": search_s,
                "TD_seconds": update_s,
            }
        )
    # Saved high-tile states, including terminal boards, use the independent reference without games.
    cp = read(reg["specs"][0]["parent"]["checkpoint_path"])
    for depth in (1, 2):
        base = CollectionLearner(cp["learner"]["spec"], plan)
        base.depth = depth
        base.restore(cp["learner"])
        resumed = CollectionLearner(base.spec, plan)
        resumed.depth = depth
        resumed.restore(cp["learner"])
        a = Game(reg["technical_seeds"][10 + depth], 12000)
        b = Game.restore(a.snapshot())
        for step in range(128):
            if a.done:
                break
            if step == 32:
                state = resumed.snapshot()
                game_state = b.snapshot()
                resumed = CollectionLearner(base.spec, plan)
                resumed.depth = depth
                resumed.restore(state)
                b = Game.restore(game_state)
            ca, cb = candidates(a.board), candidates(b.board)
            aa, bb = base.act(ca), resumed.act(cb)
            assert aa == bb
            xa, _ = a.apply(aa, ca)
            xb, _ = b.apply(bb, cb)
            assert base.observe(xa, a.board) == resumed.observe(xb, b.board)
            assert base.raw() == resumed.raw() and a.snapshot() == b.snapshot()
        assert base.snapshot()["exploration_rng"] == resumed.snapshot()["exploration_rng"]
    learner = base
    high = read("artifacts/phase727/high-tiles.json")["records"]
    for r in high[:: max(1, len(high) // 12)][:12]:
        board = (
            np.array([v.bit_length() - 1 if v else 0 for v in r["arrival_board"]], dtype=np.int8)
            if "arrival_board" in r
            else None
        )
        if board is None:
            continue
        ch = candidates(board)
        w = learner.online.weight.detach().numpy()
        q = search(ch, w, True, 2)[0]
        z = reference(ch, w)
        assert np.allclose(q[ch[2]], z[ch[2]], rtol=1e-12, atol=1e-12)
        refs += 1
        from scripts.phase723_learning import indices

        before = w.copy()
        ids = indices(board[None])[0]
        target = float(np.max(search(ch, w, True, 1)[0])) if ch[2].any() else 0.0
        error = target - float(tuple_predict(board[None], w)[0])
        expected = w.copy()
        for pattern, index in enumerate(ids):
            expected[pattern, index] = expected[pattern, index] + 0.1 * error / 17
        learner.observe(board, board)
        assert np.array_equal(w, expected)
        w[:] = before
    terminal = ((np.indices((4, 4)).sum(axis=0) % 2) + 1).astype(np.int8).reshape(16)
    assert not candidates(terminal)[2].any()
    assert learner.observe(terminal, terminal)["target"] == 0.0
    write_json(
        ROOT / "technical.json",
        {
            "passed": True,
            "full_games": 6,
            "partial_resume_pairs": 2,
            "partial_step_cap": 128,
            "rows": rows,
            "reference_boards": refs,
            "A_bitwise_compatible": True,
            "target_unchanged": True,
            "resume_checked": True,
            "search_rng_unchanged": True,
            "source_hash": reg["learner_source_sha256"],
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"register": register, "technical": technical}[sys.argv[1]]()
