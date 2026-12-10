"""Audit executed training transitions and freeze all six endpoints, without evaluation."""
# ruff: noqa: E501 -- explicit audit fields.

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048_phase14.mechanics import PATTERNS
from scripts.analyze_phase713 import verified_replay
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import indices
from scripts.phase726_run import unpack
from scripts.phase731_guard import ROOT, RUN

MARKS = (512, 1024, 2048, 4096, 8192)


def main():
    reg = read(ROOT / "registration.json")
    results = {}
    models = []
    replay_count = 0
    for spec in reg["specs"]:
        folder = RUN / "study" / spec["id"]
        cp_path = folder / "checkpoints/05000-00000.data"
        model_path = folder / "models/05000-00000.data"
        cp = read(cp_path)
        assert cp["complete_games"] == 5000 and cp["active"] is None
        assert cp["collection_depth"] == spec["depth"]
        parent = read(spec["parent"]["checkpoint_path"])
        assert (
            sha(Path(spec["parent"]["checkpoint_path"]).read_bytes())
            == spec["parent"]["checkpoint_sha256"]
        )
        old_hits = unpack(parent["address_hits"], np.uint32, (17, 65536))
        seen = np.zeros((17, 65536), bool)
        changed = unpack(cp["numerically_changed"], np.uint8, (17, 65536))
        rank_counts = np.zeros(18, np.int64)
        metrics = {
            str(t): {"afterstates": 0, "pattern_references": 0, "td_abs": [], "survival_moves": []}
            for t in MARKS
        }
        games = []
        timing = []
        total_steps = 0
        for ref, row in Store(folder / "games").iter_records():
            slot = ref["index"]
            assert slot == 3500 + len(games)
            g = row["game"]
            pre, after, *_ = verified_replay(
                g, {"step_cap": 12000}, spec["id"], slot, spec["game_seeds"][slot - 3500]
            )
            updates = row["updates"]
            assert len(updates) == g["step_count"] == len(after)
            assert all(np.isfinite([u["td_abs"], u["value"], u["target"]]).all() for u in updates)
            timing.extend(u["behavior_ns"] for u in updates)
            ids = indices(after)
            seen[np.arange(17)[None, :], ids] = True
            ranks = after[:, PATTERNS].max(axis=2)
            max_rank = after.max(axis=1)
            rank_counts += np.bincount(np.minimum(max_rank, 17), minlength=18)
            for tile in MARKS:
                rank = tile.bit_length() - 1
                m = metrics[str(tile)]
                mask = max_rank >= rank
                m["afterstates"] += int(mask.sum())
                m["pattern_references"] += int((ranks >= rank).sum())
                m["td_abs"].extend(updates[i]["td_abs"] for i in np.flatnonzero(mask))
                if g["max_tile"] >= tile:
                    first = next(i for i in range(1, len(pre)) if pre[i].max() >= rank)
                    m["survival_moves"].append(g["step_count"] - first)
            total_steps += g["step_count"]
            games.append(g)
        assert len(games) == 1500
        summary = read(folder / "summary.json")
        assert summary["additional_steps"] == summary["additional_updates"] == total_steps
        assert cp["learner"]["steps"] == parent["learner"]["steps"] + total_steps
        new_hits = unpack(cp["address_hits"], np.uint32, (17, 65536))
        assert int((new_hits.astype(np.int64) - old_hits).sum()) == 17 * total_steps
        codes = np.arange(65536)
        code_rank = np.maximum.reduce([(codes // (16**j)) % 16 for j in range(4)])
        cpu = summary["incremental_cpu_seconds"]
        for tile in MARKS:
            m = metrics[str(tile)]
            high = code_rank >= tile.bit_length() - 1
            distinct = seen[:, high]
            m.update(
                distinct_addresses=int(distinct.sum()),
                new_addresses=int((seen[:, high] & (old_hits[:, high] == 0)).sum()),
                update_target_distinct_addresses=int(distinct.sum()),
                numerically_changed_addresses=int((changed[:, high] > 0).sum()),
                mean_td_abs=float(np.mean(m["td_abs"])) if m["td_abs"] else None,
                mean_survival_moves=float(np.mean(m["survival_moves"]))
                if m["survival_moves"]
                else None,
                afterstates_per_game=m["afterstates"] / 1500,
                afterstates_per_operation=m["afterstates"] / total_steps,
                afterstates_per_cpu_second=m["afterstates"] / cpu,
            )
            del m["td_abs"]
        r = {
            **summary,
            "games": 1500,
            "best": int(np.argmax([g["score"] for g in games])),
            "high": [i for i, g in enumerate(games) if g["max_tile"] >= 1024],
            "mean_score": float(np.mean([g["score"] for g in games])),
            "hundred_game_means": [
                float(np.mean([g["score"] for g in games[i : i + 100]]))
                for i in range(0, 1500, 100)
            ],
            "maximum_tile": max(g["max_tile"] for g in games),
            "arrivals": {str(t): sum(g["max_tile"] >= t for g in games) for t in MARKS},
            "afterstate_max_rank_histogram": rank_counts.tolist(),
            "high_tile_experience": metrics,
            "distinct_update_addresses": int(seen.sum()),
            "new_addresses": int((seen & (old_hits == 0)).sum()),
            "updated_address_occurrences": 17 * total_steps,
            "numerically_changed_addresses": int((changed > 0).sum()),
            "mean_inference_ms": float(np.mean(timing) / 1e6),
            "p95_inference_ms": float(np.quantile(timing, 0.95) / 1e6),
            "nonfinite": 0,
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            "model_path": model_path.as_posix(),
            "checkpoint_path": cp_path.as_posix(),
        }
        results[spec["id"]] = r
        for stage in (4000, 5000):
            mp = folder / f"models/{stage:05d}-00000.data"
            cpfile = folder / f"checkpoints/{stage:05d}-00000.data"
            models.append(
                {
                    "id": f"{spec['id']}-games-{stage}",
                    "lineage": spec["block"],
                    "arm": "A",
                    "training_games": stage,
                    "path": mp.as_posix(),
                    "container_sha256": sha(mp.read_bytes()),
                    "model_sha256": read(mp)["sha256"],
                    "checkpoint_path": cpfile.as_posix(),
                    "checkpoint_sha256": sha(cpfile.read_bytes()),
                }
            )
        replay_count += len(games)
        print(spec["id"], "1500 replays verified", flush=True)
    fig = Figure(figsize=(9, 5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for name, r in results.items():
        ax.plot(list(range(3600, 5100, 100)), r["hundred_game_means"], marker="o", label=name)
    ax.set(
        xlabel="Cumulative training games",
        ylabel="Training score / 100-game block",
        title="Training only; epsilon0.1, not independent performance",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "learning-curves.png")
    write_json(
        ROOT / "results.json",
        {
            "training": results,
            "training_games": replay_count,
            "replays_verified": replay_count,
            "evaluation_games": 0,
            "independent_performance": "unmeasured",
            "primary_5000_minus_3500": "unmeasured",
            "scope": "Executed afterstates and their active17 addresses only; virtual search states excluded",
        },
    )
    parents = [s["parent"] for s in reg["specs"]]
    original = [
        m
        for m in read("artifacts/phase729/phase730-handoff.json")["models"]
        if m["training_games"] == 3000
    ]
    plan = {
        "models": original + parents + models,
        "evaluation_seeds": reg["evaluation_seeds"],
        "evaluation_conditions": reg["evaluation_conditions"],
        "primary": reg["primary"],
        "secondary": reg["secondary"],
        "statistics": reg["statistics"],
        "bootstrap_seed": reg["bootstrap_seed"],
        "bootstrap_draws": 20000,
        "evaluation_started": False,
        "evaluation_games_executed": 0,
    }
    write_json(ROOT / "evaluation-plan.json", plan)
    if read(ROOT / "budget-gate.json")["mode"] == "II":
        write_json(
            ROOT / "phase732-handoff.json",
            {**plan, "status": "READY_FOR_SEPARATELY_AUTHORIZED_EVALUATION"},
        )


if __name__ == "__main__":
    main()
