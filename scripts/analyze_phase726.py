"""Verify continuation tapes, address histories and complete landmark states; no evaluation."""

import time

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import unbinary
from learning_2048_phase14.mechanics import PATTERNS
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import Learner, indices
from scripts.phase726_guard import ROOT, RUN
from scripts.phase726_run import ROWS, unpack


def main():
    cpu, wall = time.process_time(), time.perf_counter()
    reg = read(ROOT / "registration.json")
    results = {}
    models = []
    codes = np.arange(65536)
    code_rank = np.maximum.reduce([(codes // 16**j) % 16 for j in range(4)])
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    cpufig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(cpufig)
    cx = cpufig.subplots()
    count = 0
    for spec in reg["specs"]:
        name = spec["id"]
        folder = RUN / "study" / name
        summary = read(folder / "summary.json")
        parent = spec["parent"]
        origin = read(ROOT / f"parent-addresses-{spec['block']}.json")
        parent_hits = unpack(origin["hits_uint32_zlib"], np.uint32, (17, 65536))
        hits = parent_hits.copy()
        high = np.array(origin["pattern_rank_counts"], np.uint64)
        board_ranks = np.zeros(18, np.int64)
        diagnostics = {r["games"]: r for _, r in Store(folder / "diagnostics").iter_records()}
        games = []
        blocks = []
        group = []
        stats = []
        total = []
        steps = origin["steps"]
        for ref, row in Store(folder / "games").iter_records():
            slot = ref["index"]
            seed = spec["game_seeds"][slot - 500]
            assert slot == 500 + len(games)
            g = row["game"]
            _, after, *_ = verified_replay(g, {"step_cap": 12000}, name, slot, seed)
            assert len(row["updates"]) == g["step_count"]
            ids = indices(after)
            np.add.at(hits, (ROWS[None, :], ids), 1)
            ranks = after[:, PATTERNS].max(axis=2)
            for p in range(17):
                high[p] += np.bincount(np.minimum(ranks[:, p], 17), minlength=18).astype(np.uint64)
            board_ranks += np.bincount(np.minimum(after.max(axis=1), 17), minlength=18)
            values = np.array(
                [[u["td_abs"], u["value"], u["target"], u["loss"]] for u in row["updates"]]
            )
            assert np.isfinite(values).all()
            # Aggregate sufficient statistics, retaining exact per-transition journals separately.
            stats.append(
                [
                    len(values),
                    *values.sum(axis=0).tolist(),
                    *values.min(axis=0).tolist(),
                    *values.max(axis=0).tolist(),
                ]
            )
            steps += g["step_count"]
            assert row["cumulative_steps"] == row["cumulative_updates"] == steps
            games.append(g)
            group.append(g)
            count += 1
            cumulative = slot + 1
            if cumulative % 100 == 0:
                d = diagnostics[cumulative]
                assert d["cumulative_steps"] == steps and d["nonfinite"] == 0
                blocks.append({"last_game": cumulative, **summarize_games(group), "diagnostics": d})
                total += stats
                stats = []
                group = []
            if cumulative in (1000, 2000, 3000):
                cp_path = folder / f"checkpoints/{cumulative:05d}-00000.data"
                cp = read(cp_path)
                assert (
                    cp["run_id"] == name
                    and cp["complete_games"] == cumulative
                    and cp["active"] is None
                )
                assert cp["parent_checkpoint_sha256"] == parent["checkpoint_sha256"]
                assert np.array_equal(unpack(cp["address_hits"], np.uint32, (17, 65536)), hits)
                assert np.array_equal(np.array(cp["pattern_rank_counts"], np.uint64), high)
                loaded = Learner(parent["spec"], read("artifacts/phase723/plan.json"))
                loaded.restore(cp["learner"])
                assert (
                    loaded.steps == loaded.updates == steps
                    and loaded.optimizer is None
                    and loaded.target is None
                    and loaded.replay is None
                )
                path = folder / f"models/{cumulative:05d}-00000.data"
                raw = unbinary(read(path)["weights"])
                assert (
                    raw == loaded.raw()
                    and sha(raw) == read(path)["sha256"]
                    and np.isfinite(np.frombuffer(raw, np.float32)).all()
                )
                changed = unpack(cp["numerically_changed"], np.uint8, (17, 65536))
                parent_raw = np.frombuffer(unbinary(read(parent["path"])["weights"]), np.float32)
                assert np.all((np.frombuffer(raw, np.float32) != parent_raw) <= changed.ravel())
                models.append(
                    {
                        "id": f"{name}-games-{cumulative}",
                        "lineage": spec["block"],
                        "training_games": cumulative,
                        "path": path.as_posix(),
                        "model_sha256": sha(raw),
                        "container_sha256": sha(path.read_bytes()),
                        "checkpoint_path": cp_path.as_posix(),
                        "checkpoint_sha256": sha(cp_path.read_bytes()),
                        "cumulative_cpu_seconds": summary["cumulative_cpu_seconds"]
                        if cumulative == 3000
                        else cp["cumulative_cpu_seconds"],
                    }
                )
        assert len(games) == 2500 and steps == summary["cumulative_steps"]
        assert int(hits.sum()) == 17 * steps and np.all(high.sum(axis=1) == steps)
        final = read(folder / "checkpoints/03000-00000.data")
        changed = unpack(final["numerically_changed"], np.uint8, (17, 65536))
        a = np.array(total)
        n = int(a[:, 0].sum())
        assert n == summary["additional_updates"]
        td = {
            "count": n,
            "mean_td_abs": float(a[:, 1].sum() / n),
            "mean_value": float(a[:, 2].sum() / n),
            "mean_target": float(a[:, 3].sum() / n),
            "mean_loss": float(a[:, 4].sum() / n),
            "min_td_value_target_loss": a[:, 5:9].min(axis=0).tolist(),
            "max_td_value_target_loss": a[:, 9:13].max(axis=0).tolist(),
            "nonfinite": 0,
        }
        high_updates = {}
        for tile in (512, 1024, 2048, 4096, 8192):
            rank = tile.bit_length() - 1
            mask = code_rank >= rank
            updates = int((hits[:, mask].astype(np.int64) - parent_hits[:, mask]).sum())
            assert updates == int(
                (high - np.array(origin["pattern_rank_counts"], np.uint64))[:, rank:].sum()
            )
            high_updates[str(tile)] = {
                "additional_board_transitions": int(board_ranks[rank:].sum()),
                "additional_pattern_address_updates": updates,
                "pattern_update_denominator": n * 17,
                "cumulative_distinct_high_rank_addresses": int(np.count_nonzero(hits[:, mask])),
                "possible_high_rank_addresses": int(mask.sum() * 17),
                "per_pattern_additional_updates": (
                    high - np.array(origin["pattern_rank_counts"], np.uint64)
                )[:, rank:]
                .sum(axis=1)
                .tolist(),
            }
        r = {
            **summary,
            **summarize_games(games),
            "blocks": blocks,
            "td": td,
            "high_tile_updates": high_updates,
            "cumulative_visited_addresses": int(np.count_nonzero(hits)),
            "cumulative_visited_fraction": float(np.mean(hits > 0)),
            "actual_changed_addresses_since500": int(np.count_nonzero(changed)),
            "actual_changed_fraction_since500": float(np.mean(changed > 0)),
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            "best": int(np.argmax([g["score"] for g in games])),
            "high": [i for i, g in enumerate(games) if g["max_tile"] >= 1024],
        }
        results[name] = r
        parent_result = read("artifacts/phase724/results.json")["training"][parent["id"]]
        xs = [500] + [b["last_game"] for b in blocks]
        ys = [parent_result["blocks"][-1]["mean_score"]] + [b["mean_score"] for b in blocks]
        times = [parent_result["cpu_seconds"]] + [
            b["diagnostics"]["cumulative_cpu_seconds"] for b in blocks
        ]
        ax.plot(xs, ys, label=name[-1], marker=".")
        cx.plot(times, ys, label=name[-1], marker=".")
        models.append(
            {
                "id": f"{name}-games-500",
                "lineage": spec["block"],
                "training_games": 500,
                **{
                    k: parent[k]
                    for k in (
                        "path",
                        "model_sha256",
                        "container_sha256",
                        "checkpoint_path",
                        "checkpoint_sha256",
                    )
                },
            }
        )
        print(name, "2500 replays and three complete milestones verified", flush=True)
    assert count == 7500 and len(models) == 12
    write_json(
        ROOT / "results.json",
        {
            "training": results,
            "replays_verified": count,
            "new_models": 9,
            "full_final_checkpoints": 3,
            "formal_evaluation_games": 0,
            "technical_games": 0,
            "analysis_cpu_seconds": time.process_time() - cpu,
            "analysis_wall_seconds": time.perf_counter() - wall,
            "coverage_scope": (
                "Cumulative address visits include verified parent500; "
                "numerical-change mask measures additional2500 only"
            ),
        },
    )
    controls = reg["phase727"]["fixed_controls"]
    write_json(
        ROOT / "phase727-handoff.json",
        {
            "models": models,
            "fixed_first_generation_models": controls,
            "evaluation_seeds": reg["evaluation_seeds"],
            "bootstrap_seed": reg["bootstrap_seed"],
            "bootstrap_draws": 20000,
            "evaluation_conditions": reg["phase727"],
            "evaluation_started": False,
            "evaluation_games_executed": 0,
            "conditions": 17,
            "planned_evaluation_games": 3400,
            "additional_training_games": 7500,
            "replays_verified": 7500,
            "learner_source_sha256": reg["learner_source_sha256"],
            "selection": "All3 lineages and all4 milestones, no score selection",
            "complete_final_checkpoints": [m for m in models if m["training_games"] == 3000],
        },
    )
    write_json(
        ROOT / "seed-usage-audit.json",
        {
            "used_training_seeds": [s for r in reg["specs"] for s in r["game_seeds"]],
            "formal_training_games": 7500,
            "technical_games": 0,
            "reserved_evaluation_seeds": reg["evaluation_seeds"],
            "evaluation_seeds_unused": True,
            "formal_evaluation_games": 0,
            "historical_overlap": 0,
        },
    )
    for axis in (ax, cx):
        axis.set(
            ylabel="100-game mean training merge score",
            title="One-step epsilon0.1 learning only; independent performance unmeasured",
        )
        axis.legend(title="Lineage")
        axis.grid(alpha=0.2)
    ax.set_xlabel("Cumulative training games")
    cx.set_xlabel("Cumulative recorded training CPU seconds")
    fig.savefig(ROOT / "growth-games.png", dpi=150)
    cpufig.savefig(ROOT / "growth-cpu.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
