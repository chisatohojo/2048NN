"""Verify all sealed curriculum tapes, raw models and continuation checkpoints."""

# ruff: noqa: E501
import random
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import unbinary
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import indices
from scripts.phase726_run import restore_rng, tuples, unpack
from scripts.phase733_experiment import learner, restored, verify_tape
from scripts.phase733_guard import ROOT, RUN


def main():
    cpu = time.process_time()
    reg = read(ROOT / "registration.json")
    results = {}
    models = []
    replays = 0
    catalog = []
    for pool in read(ROOT / "pools.json")["pools"]:
        b = pool["lineage"]
        folder = RUN / "acquisition" / f"lineage-{b}" / "games"
        acquired = [row["game"] for _, row in Store(folder).iter_records()]
        catalog.append(
            {
                "name": f"acquisition-{b}",
                "path": folder.as_posix(),
                "role": "acquisition",
                "games": 100,
                "best": int(np.argmax([g["score"] for g in acquired])),
                "high": [i for i, g in enumerate(acquired) if g["max_tile"] >= 2048],
                "label": f"Acquisition {b}; fixed2; no updates",
            }
        )
    fig = Figure(figsize=(9, 5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for folder in sorted((RUN / "study").glob("*")):
        if not (folder / "summary.json").exists():
            continue
        summary = read(folder / "summary.json")
        cp = read(summary["checkpoint_path"])
        b = summary["lineage"]
        parent = reg["parents"][b]
        oldcp = read(parent["checkpoint_path"])
        initial_hits = unpack(oldcp["address_hits"], np.uint32, (17, 65536))
        newhits = unpack(cp["address_hits"], np.uint32, (17, 65536))
        changed = unpack(cp["changed"], np.uint8, (17, 65536))
        assert (
            cp["stats"]["transitions"] == 300000
            and cp["learner"]["steps"] - oldcp["learner"]["steps"] == 300000
        )
        assert cp["learner"]["updates"] - oldcp["learner"]["updates"] == 300000
        assert int(newhits.sum() - initial_hits.sum()) == 17 * 300000
        raw = unbinary(read(summary["model_path"])["weights"])
        assert sha(raw) == summary["model_sha256"]
        agent, _ = learner(parent)
        agent.restore(cp["learner"])
        assert sha(agent.raw()) == sha(raw)
        snapshot = agent.snapshot()
        assert {k: v for k, v in snapshot.items() if k != "state"} == {
            k: v for k, v in cp["learner"].items() if k != "state"
        }
        restore_rng(cp)
        assert (
            random.getstate() == tuples(cp["python_rng"])
            and torch.get_rng_state().tolist() == cp["torch_rng"]
        )
        current = np.random.get_state()
        saved = cp["numpy_global_rng"]
        assert (
            current[0] == saved[0]
            and current[1].tolist() == saved[1]
            and list(current[2:]) == saved[2:]
        )
        for key in ("start_rng", "select_rng", "last_environment_rng"):
            generator = np.random.default_rng()
            generator.bit_generator.state = cp[key]
            assert generator.bit_generator.state == cp[key]
        assert agent.optimizer is None and agent.target is None and agent.replay is None
        if cp["active"]:
            assert restored(cp["active"]).snapshot() == cp["active"]
        scores = []
        maximum = []
        timings = []
        role_data = {
            r: {
                "episodes": 0,
                "transitions": 0,
                "score_sum": 0,
                "new_arrivals": {str(t): 0 for t in (1024, 2048, 4096, 8192)},
            }
            for r in ("normal", "high")
        }
        metrics = {
            str(t): {"real_transitions": 0, "pattern_references": 0}
            for t in (1024, 2048, 4096, 8192)
        }
        ranks = np.zeros(18, np.int64)
        counts = np.zeros((17, 65536), np.uint32)
        draws = []
        partials = 0
        start_check = np.random.default_rng(reg["blocks"][str(b)]["start_draw"])
        pool_check = np.random.default_rng(reg["blocks"][str(b)]["pool_draw"])
        pool_size = len(read(RUN / "acquisition" / f"lineage-{b}" / "pool.json")["pool"])
        ordinals = {"normal": 0, "high": 0}
        for ref, row in Store(folder / "games").iter_records():
            assert ref["index"] == len(scores)
            after = verify_tape(row)
            g = row["game"]
            updates = row["updates"]
            assert len(updates) == len(after)
            assert row["role"] in role_data
            if summary["arm"] == "B":
                assert row["start_draw"] == float(start_check.random())
            seed_kind = "normal" if row["role"] == "normal" else "high_environment"
            assert g["seed"] == reg["blocks"][str(b)][seed_kind] + ordinals[row["role"]]
            ordinals[row["role"]] += 1
            if row["role"] == "high":
                assert row["pool_index"] == int(pool_check.integers(pool_size))
                p = read(RUN / "acquisition" / f"lineage-{b}" / "pool.json")["pool"][
                    row["pool_index"]
                ]
                assert g["start"]["board"] == [0 if x == 0 else 1 << x for x in p["board"]]
                assert row["start_draw"] < 0.1
            else:
                assert row["start_draw"] is None or row["start_draw"] >= 0.1
            if row["start_draw"] is not None:
                draws.append(row["start_draw"])
            role = role_data[row["role"]]
            role["episodes"] += 1
            role["transitions"] += len(after)
            role["score_sum"] += g["score"]
            for t in (1024, 2048, 4096, 8192):
                role["new_arrivals"][str(t)] += max(g["start"]["board"]) < t and any(
                    m["tile"] >= t for m in g["milestones"]
                )
                metrics[str(t)]["real_transitions"] += int(
                    (after.max(axis=1) >= t.bit_length() - 1).sum()
                )
                metrics[str(t)]["pattern_references"] += int(
                    (after[:, PATTERNS] == t.bit_length() - 1).any(axis=2).sum()
                )
            ids = indices(after)
            for p in range(17):
                counts[p] += np.bincount(ids[:, p], minlength=65536).astype(np.uint32)
            ranks += np.bincount(np.minimum(after.max(axis=1), 17), minlength=18)
            assert all(np.isfinite([u["value"], u["target"], u["td_abs"]]).all() for u in updates)
            timings.extend(u["behavior_ns"] for u in updates)
            scores.append(g["score"])
            maximum.append(g["max_tile"])
            partials += g["end_reason"] == "transition_budget"
            replays += 1
        assert sum(r["transitions"] for r in role_data.values()) == 300000
        assert (
            start_check.bit_generator.state == cp["start_rng"]
            and pool_check.bit_generator.state == cp["select_rng"]
        )
        assert np.array_equal(newhits - initial_hits, counts)
        assert (
            role_data["normal"]["transitions"] == summary["normal_transitions"]
            and role_data["high"]["transitions"] == summary["high_transitions"]
        )
        if cp["active"]:
            assert partials == 1 and len(cp["pending"]) == len(unbinary(cp["active"]["tape"]))
        else:
            assert partials == 0
        codes = np.arange(65536)
        address_metrics = {}
        for t in (1024, 2048, 4096, 8192):
            mask = np.logical_or.reduce(
                [((codes // 16**j) % 16) == t.bit_length() - 1 for j in range(4)]
            )
            address_metrics[str(t)] = {
                "references": int(counts[:, mask].sum()),
                "distinct_updated": int((counts[:, mask] > 0).sum()),
                "new_unique": int(((counts[:, mask] > 0) & (initial_hits[:, mask] == 0)).sum()),
                "numerically_changed": int((changed[:, mask] > 0).sum()),
            }
            assert address_metrics[str(t)]["references"] == metrics[str(t)]["pattern_references"]
        row = {
            **summary,
            "games": len(scores),
            "best": int(np.argmax(scores)),
            "high": [i for i, x in enumerate(maximum) if x >= 2048],
            "mean_score": float(np.mean(scores)),
            "maximum_tile": max(maximum),
            "scores": scores,
            "role_data": role_data,
            "realized_high_episode_fraction": summary["high_episodes"] / summary["episodes"],
            "realized_high_transition_fraction": summary["high_transitions"] / 300000,
            "high_tile_experience": metrics,
            "address_metrics": address_metrics,
            "max_rank_visits": ranks.tolist(),
            "new_unique_addresses": int(((counts > 0) & (initial_hits == 0)).sum()),
            "numerically_changed_addresses": int((changed > 0).sum()),
            "visited_fraction": float((newhits > 0).mean()),
            "mean_inference_ms": float(np.mean(timings) / 1e6),
            "p95_inference_ms": float(np.quantile(timings, 0.95) / 1e6),
            "partial_episodes": partials,
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            "nonfinite": 0,
        }
        results[folder.name] = row
        model = {
            "id": folder.name,
            "arm": summary["arm"],
            "lineage": b,
            "additional_transitions": 300000,
            "path": summary["model_path"],
            "model_sha256": sha(raw),
            "container_sha256": sha(Path(summary["model_path"]).read_bytes()),
            "checkpoint_path": summary["checkpoint_path"],
            "checkpoint_sha256": sha(Path(summary["checkpoint_path"]).read_bytes()),
            "architecture": "17x65536-FP32",
            "method": "original1step-onlineTD",
            "full_state_restore_verified": True,
        }
        models.append(model)
        catalog.append(
            {
                "name": folder.name,
                "path": (folder / "games").as_posix(),
                "role": "training",
                "games": len(scores),
                "label": folder.name
                + "; recorded normal/high starts; independent performance unmeasured",
            }
        )
        blocks = [float(np.mean(scores[i : i + 100])) for i in range(0, len(scores), 100)]
        ax.plot(np.arange(len(blocks)) * 100, blocks, label=folder.name)
        print(folder.name, "300000 transitions and", len(scores), "tapes verified", flush=True)
    assert len(results) == 6 and sum(r["transitions"] for r in results.values()) == 1800000
    ax.set(
        xlabel="Training episode blocks; start mixes differ",
        ylabel="Segment score; NOT independent performance",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "learning-curves.png")
    write_json(
        ROOT / "results.json",
        {
            "training": results,
            "formal_transitions": 1800000,
            "training_replays_verified": replays,
            "acquisition_replays_verified": 300,
            "independent_evaluation_games": 0,
            "primary_B_minus_A": "unmeasured",
            "analysis_cpu_seconds": time.process_time() - cpu,
        },
    )
    write_json(ROOT / "catalog.json", {"lineages": catalog})
    write_json(
        ROOT / "phase734-handoff.json",
        {
            "status": "READY_FOR_SEPARATELY_AUTHORIZED_EVALUATION",
            "models": reg["parents"] + models,
            "evaluation_seeds": reg["evaluation_seeds"],
            "evaluation_conditions": reg["evaluation"],
            "primary": reg["primary"],
            "bootstrap_seed": reg["bootstrap_seed"],
            "bootstrap_draws": 20000,
            "models_frozen": True,
            "evaluation_games_executed": 0,
            "statistics": "Shared200-seed paired percentile95 and separate3-lineage t(df2) reference95; 3 independent learning pairs, not600 replicates",
            "secondary": "A-parent,B-parent; tile arrivals and post-arrival survival; costs and coverage; descriptive unadjusted",
        },
    )


if __name__ == "__main__":
    main()
