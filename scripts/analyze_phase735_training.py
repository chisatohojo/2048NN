# ruff: noqa: E501 -- registered labels and audit assertions.
"""Stream sealed real trajectories and reconcile visits, delayed updates and RNG."""

import random
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import ranks
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase712_replay import replay_tape
from scripts.phase720_config import read
from scripts.phase723_learning import indices
from scripts.phase726_run import restore_rng, tuples, unpack
from scripts.phase735_experiment import learner, restored, verify_tape
from scripts.phase735_guard import ROOT, RUN


def main():
    started = time.process_time()
    reg = read(ROOT / "registration.json")
    results, models, stability, catalog = {}, [], {}, []
    fig = Figure(figsize=(9, 5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for folder in sorted((RUN / "study").glob("*")):
        summary = read(folder / "summary.json")
        cp = read(summary["checkpoint_path"])
        parent = reg["parents"][summary["lineage"]]
        old = read(parent["checkpoint_path"])
        model, _ = learner(parent, summary["arm"])
        model.restore(cp["learner"])
        assert sha(model.raw()) == summary["model_sha256"]
        assert sha(unbinary(read(summary["model_path"])["weights"])) == summary["model_sha256"]
        assert model.steps - old["learner"]["steps"] == 300000
        queue = getattr(model, "delayed_queue", [])
        assert model.updates - old["learner"]["updates"] + len(queue) == 300000
        restore_rng(cp)
        assert random.getstate() == tuples(cp["python_rng"])
        assert torch.get_rng_state().tolist() == cp["torch_rng"]
        nr = np.random.get_state()
        assert [nr[0], nr[1].tolist(), *nr[2:]] == cp["numpy_global_rng"]
        if cp["active"]:
            assert restored(cp["active"]).snapshot() == cp["active"]
        fresh = np.zeros((17, 65536), np.uint32)
        updated = np.zeros_like(fresh)
        changed = np.zeros_like(fresh, dtype=bool)
        total = done = partials = 0
        scores, maxima, blocks = [], [], []
        high = {
            str(t): {"real_afterstates": 0, "pattern_references": 0}
            for t in (512, 1024, 2048, 4096, 8192)
        }
        for ref, record in Store(folder / "games").iter_records():
            g = record["game"]
            assert ref["index"] == len(scores)
            assert g["seed"] == reg["blocks"][str(summary["lineage"])]["normal"] + len(scores)
            assert record["role"] == "normal" and max(g["start"]["board"]) <= 4
            after = verify_tape(record)
            _, _, realized = replay_tape(
                ranks(g["start"]["board"]), np.frombuffer(unbinary(g["moves_b64"]), np.uint8)
            )
            rewards = np.diff(realized) / 1024
            ids = indices(after)
            for p in range(17):
                fresh[p] += np.bincount(ids[:, p], minlength=65536).astype(np.uint32)
            rows = record["updates"]
            rowids = np.array([r["addresses"] for r in rows], np.int64).reshape(-1, 17)
            for i, row in enumerate(rows):
                assert row["experience_step"] == old["learner"]["steps"] + done + i + 1
                local = row["experience_step"] - old["learner"]["steps"] - total - 1
                assert np.array_equal(rowids[i], ids[local])
                assert np.isfinite([row["value"], row["target"], row["td_abs"]]).all()
                if summary["arm"] == "B":
                    count = row["future_real_rewards"]
                    assert count == min(5, len(after) - local - 1)
                    assert row["real_reward_sum"] == float(
                        rewards[local + 1 : local + 1 + count].sum()
                    )
                    assert row["target"] == row["real_reward_sum"] + row["bootstrap"]
                    assert not row["natural_terminal"] or row["bootstrap"] == 0
            for p in range(17):
                updated[p] += np.bincount(rowids[:, p], minlength=65536).astype(np.uint32)
            flags = np.array([r["numerical_changes"] for r in rows], bool).reshape(-1, 17)
            for p in range(17):
                changed[p, rowids[flags[:, p], p]] = True
            for tile, v in high.items():
                rank = int(tile).bit_length() - 1
                v["real_afterstates"] += int((after.max(axis=1) >= rank).sum())
                v["pattern_references"] += int((after[:, PATTERNS] == rank).any(axis=2).sum())
            assert len(record["behavior_timings"]) == len(after)
            total += len(after)
            done += len(rows)
            partials += g["end_reason"] == "transition_budget"
            scores.append(g["score"])
            maxima.append(g["max_tile"])
        assert total == 300000 and done + len(queue) == total
        assert np.array_equal(
            fresh,
            unpack(cp["address_hits"], np.uint32, fresh.shape)
            - unpack(old["address_hits"], np.uint32, fresh.shape),
        )
        assert np.array_equal(updated, unpack(cp["updated_hits"], np.uint32, fresh.shape))
        assert np.array_equal(changed, unpack(cp["changed"], np.uint8, fresh.shape).astype(bool))
        assert partials == int(cp["active"] is not None)
        if queue:
            assert [q["experience_step"] for q in queue] == list(
                range(model.steps - len(queue) + 1, model.steps + 1)
            )
            assert [q["after"] for q in queue] == after[-len(queue) :].tolist()
            assert [q["reward"] for q in queue] == rewards[-len(queue) :].tolist()
        if cp["active"]:
            assert cp["pending"] == rows and cp["learner"].get("delayed_queue", []) == queue
        inherited = unpack(old["address_hits"], np.uint32, fresh.shape)
        blocks = [r for _, r in Store(folder / "stability").iter_records()]
        results[folder.name] = {
            **summary,
            "replays_verified": len(scores),
            "partial_episodes": partials,
            "mean_training_score": float(np.mean(scores)),
            "maximum_tile": max(maxima),
            "arrivals": {
                str(t): sum(x >= t for x in maxima) for t in (512, 1024, 2048, 4096, 8192)
            },
            "scores": scores,
            "new_addresses": int(((fresh > 0) & (inherited == 0)).sum()),
            "numerically_changed_addresses": int(changed.sum()),
            "updated_addresses": int((updated > 0).sum()),
            "visited_address_fraction": float(np.mean(inherited + fresh > 0)),
            "high_tile_experience": high,
            "weight_max_abs": float(np.abs(model.online.weight.detach().numpy()).max()),
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            "RNG_queue_and_checkpoint_restore_verified": True,
        }
        stability[folder.name] = {
            "blocks": blocks,
            "warnings": summary["warning_count"],
            "stopped": cp["stability_state"]["stopped"],
            "nonfinite": 0,
        }
        means = [float(np.mean(scores[i : i + 100])) for i in range(0, len(scores), 100)]
        ax.plot(np.arange(len(means)) * 100, means, label=folder.name)
        models.append(
            {
                "id": folder.name,
                "arm": summary["arm"],
                "lineage": summary["lineage"],
                "stage_code": 1 if summary["arm"] == "A" else 2,
                "path": summary["model_path"],
                "model_sha256": summary["model_sha256"],
                "container_sha256": sha(Path(summary["model_path"]).read_bytes()),
                "checkpoint_path": summary["checkpoint_path"],
                "checkpoint_sha256": sha(Path(summary["checkpoint_path"]).read_bytes()),
                "real_transitions": 300000,
            }
        )
        catalog.append(
            {
                "name": folder.name,
                "path": (folder / "games").as_posix(),
                "games": len(scores),
                "best": int(np.argmax(scores)),
                "high": [i for i, v in enumerate(maxima) if v >= 2048],
                "role": "training",
                "label": f"{summary['arm']}: normal-start learning, not independent performance",
            }
        )
        print(folder.name, total, done, len(queue), "verified", flush=True)
    assert len(results) == 6 and sum(r["transitions"] for r in results.values()) == 1800000
    write_json(
        ROOT / "training-results.json",
        {
            "training": results,
            "formal_transitions": 1800000,
            "replays_verified": sum(r["replays_verified"] for r in results.values()),
            "analysis_cpu_seconds": time.process_time() - started,
        },
    )
    write_json(ROOT / "training-stability.json", stability)
    write_json(ROOT / "catalog.json", {"entries": catalog})
    pp = [{**p, "arm": "P", "stage_code": 0} for p in reg["parents"]]
    plan = {
        "models": pp + models,
        "evaluation_seeds": reg["evaluation_seeds"],
        "bootstrap_seed": reg["bootstrap_seed"],
        "bootstrap_draws": 20000,
        "evaluation_conditions": reg["evaluation"],
        "primary": reg["primary"],
        "mode": read(ROOT / "budget-gate.json")["mode"],
        "evaluation_games_executed": 0,
    }
    write_json(ROOT / "evaluation-plan.json", plan)
    if plan["mode"] == "II":
        write_json(ROOT / "phase736-handoff.json", plan)
    ax.set(
        xlabel="Training episode (100-episode blocks)",
        ylabel="Training score, not independent performance",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "training-curves.png")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
