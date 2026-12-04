"""Replay the sealed study and compare Phase 7.17's paired conditions."""

from collections import defaultdict
from statistics import mean

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import decode_timing, unbinary
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import layout, pair
from scripts.analyze_phase710 import update_summary
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import pointer, summarize_games
from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store
from scripts.phase710_config import require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase717_config import ROOT, STUDY, evaluation_seeds, registered, specs
from scripts.phase717_learning import SECOND, journal, weights
from scripts.phase717_statistics import contrast


def blocks(groups):
    return [{"position": key, **summarize_games(values)} for key, values in groups.items()]


def fit(plan, source, spec, final, starts):
    name = spec["id"]
    folder = STUDY / name
    identity = checkpoint_identity(plan, spec, source)
    intervals, receipt = journal(folder, identity)
    require(receipt == final and receipt["status"] == "complete", "CPU receipt differs")
    raw, model = weights(STUDY, plan, spec, source)
    require(model["sha256"] == receipt["final_sha256"], "Final raw weights differ")
    rows = []
    updates, index, high = [], [], []
    game_groups, cpu_groups = defaultdict(list), defaultdict(list)
    steps = high_boards = last_cpu = last_wall = 0
    for ref, ckpt in checkpoint_rows(folder, identity):
        require(ckpt["architecture"] == spec["architecture"], "Checkpoint architecture differs")
        for offset, row in enumerate(ckpt["games"]):
            slot = len(rows)
            seed = spec["game_seeds"][slot]
            game = row["game"]
            _, after, _, _, _ = verified_replay(game, plan, name, slot, seed)
            start = game["start"]["board"]
            require(starts.setdefault(seed, start) == start, "Paired training start differs")
            steps += game["step_count"]
            high_boards += int(np.count_nonzero(after.max(axis=1) >= 10))
            require(
                row["steps"] == steps
                and row["afterstates_ge1024"] == high_boards
                and last_cpu <= row["cpu_ns"] <= receipt["cpu_ns"]
                and last_wall <= row["wall_ns"] <= receipt["wall_ns"],
                "Per-game accounting differs",
            )
            last_cpu, last_wall = row["cpu_ns"], row["wall_ns"]
            rows.append(game)
            index.append([ref["index"], offset])
            if game["max_tile"] >= 1024:
                high.append(pointer(game, slot, role="training"))
            game_groups[slot // 100 * 100 + 1].append(game)
            cpu_groups[row["cpu_ns"] // (5 * SECOND) * 5].append(game)
        for update in ckpt["updates"]:
            require(
                update["update"] == len(updates) + 1
                and update["step"] == plan["warmup"] + len(updates) * plan["update_every"]
                and all(
                    np.isfinite(update[k]).all()
                    for k in ("loss", "td_abs", "gradient_l2", "value", "target")
                ),
                "Update order or non-finite values differ",
            )
            updates.append(update)
        learner = ckpt["learner"]
        active = len(unbinary(ckpt["active"]["tape"])) if ckpt["active"] else 0
        require(
            learner["steps"] == steps + active
            and learner["updates"] == len(updates)
            and learner["syncs"] == len(updates) // plan["sync_every"]
            and learner["replay"]["size"] == min(plan["capacity"], steps + active),
            "Checkpoint learning counters differ",
        )
    require(
        ref["sha256"] == receipt["checkpoint_sha256"]
        and ckpt["active"] is None
        and receipt["games"] == model["training_games"] == len(rows)
        and receipt["steps"] == steps
        and receipt["updates"] == len(updates)
        and receipt["afterstates_ge1024"] == high_boards
        and model["training_cpu_ns"] == receipt["cpu_ns"]
        and checksum(unbinary(learner["online"])) == checksum(raw)
        and receipt["previous_game_boundary_cpu_ns"] < spec["cpu_limit_ns"] <= receipt["cpu_ns"],
        "Final training archive or CPU boundary differs",
    )
    cpu = receipt["cpu_ns"] / SECOND
    initial = [row for _, row in Store(folder / "clock-start").iter_records()]
    publication = pair(folder / "publication", 0, 0)
    best = max(range(len(rows)), key=lambda i: rows[i]["score"])
    return {
        "architecture": spec["architecture"],
        "pair": spec["pair"],
        "games": len(rows),
        "cpu_seconds": cpu,
        "wall_seconds": receipt["wall_ns"] / SECOND,
        "cpu_overrun_seconds": (receipt["cpu_ns"] - spec["cpu_limit_ns"]) / SECOND,
        "previous_boundary_cpu_seconds": receipt["previous_game_boundary_cpu_ns"] / SECOND,
        "intervals": intervals,
        "steps": steps,
        "updates": len(updates),
        "syncs": receipt["syncs"],
        "games_per_cpu_s": len(rows) / cpu,
        "steps_per_cpu_s": steps / cpu,
        "updates_per_cpu_s": len(updates) / cpu,
        "peak_rss_bytes": receipt["peak_rss_bytes"],
        "initialization_cpu_seconds": sum(r["initialization_cpu_ns"] for r in initial) / SECOND,
        "initialization_wall_seconds": sum(r["initialization_wall_ns"] for r in initial) / SECOND,
        "final_checkpoint_and_digest": receipt["final_checkpoint_and_digest"],
        "publication": publication,
        "afterstates_ge1024": high_boards,
        "archive": summarize_games(rows),
        "game_blocks": blocks(game_groups),
        "cpu_blocks": blocks(cpu_groups),
        "td": update_summary(updates),
        "model_sha256": model["sha256"],
        "model_bytes": len(raw),
        "training_index": index,
        "bytes": bytes_used(folder),
        "checkpoint_count": ref["index"] + 1,
        "best": pointer(rows[best], best, role="training"),
        "high_tiles": high,
    }


def evaluated(plan, name, expected_hash, profile, starts):
    seeds = evaluation_seeds(plan)
    root = STUDY / "evaluation"
    require(layout(root, name) == [(i, 0) for i in range(len(seeds))], "Wrong evaluation layout")
    games, timing, high = [], [], []
    nodes = leaves = 0
    for slot, seed in enumerate(seeds):
        row = pair(root / name, slot, 0)
        game = row["game"]
        require(row["model_sha256"] == profile["model_sha256"] == expected_hash, "Wrong weights")
        verified_replay(game, plan, name, slot, seed)
        start = game["start"]["board"]
        require(starts.setdefault(seed, start) == start, "Evaluation common start differs")
        require(
            row["tie_rng_final"] == np.random.default_rng(seed + 2**40).bit_generator.state,
            "Neural-2 accessed the RNG",
        )
        durations = decode_timing(row)
        require(len(durations) == game["step_count"] and np.all(durations > 0), "Invalid timings")
        nodes += row["nodes"]
        leaves += row["leaves"]
        games.append(game)
        timing.append(durations)
        if game["max_tile"] >= 1024:
            high.append(pointer(game, slot, role="independent"))
    ns = np.concatenate(timing)
    require(profile["steps"] == len(ns) and profile["games"] == len(games), "Sealed totals differ")
    best = max(range(len(games)), key=lambda i: games[i]["score"])
    return {
        **summarize_games(games),
        "scores": [g["score"] for g in games],
        "reached_flags": {str(t): [int(g["max_tile"] >= t) for g in games] for t in (2048, 4096)},
        "mean_inference_ms": float(ns.mean() / 1e6),
        "p95_inference_ms": float(np.percentile(ns, 95) / 1e6),
        "nodes": nodes,
        "leaves": leaves,
        "mean_nodes": nodes / len(ns),
        "seconds": profile["seconds"],
        "best": pointer(games[best], best, role="independent"),
        "high_tiles": high,
        "bytes": bytes_used(root / name),
    }


def draw(fits, key, filename, title, x_label):
    with mpl.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        chart = Figure(figsize=(12, 6.5), dpi=140, layout="constrained")
        FigureCanvasAgg(chart)
        chart.suptitle(f"Phase 7.17 | {title}", fontweight="bold")
        axes = chart.subplots(2, 3, sharex=True, sharey=True).ravel()
        for row in fits.values():
            ax = axes[row["pair"] - 1]
            local = row["architecture"] == "local"
            values = row[key]
            ax.plot(
                [v["position"] for v in values],
                [v["mean_score"] for v in values],
                marker="o",
                markersize=3,
                color="#247c64" if local else "#566c9a",
                label="B · Shared local" if local else "A · MLP",
            )
            ax.set_title(f"Pair {row['pair']}")
        for ax in axes:
            ax.grid(axis="y", alpha=0.2)
        for ax in axes[3:]:
            ax.set_xlabel(x_label)
        for ax in (axes[0], axes[3]):
            ax.set_ylabel("Mean merged score")
        axes[0].legend(frameon=False)
        with (ROOT / filename).open("xb") as stream:
            chart.savefig(stream, format="png")


def main():
    plan, source = registered()
    final = pair(STUDY / "final", 0, 0)
    frozen = pair(STUDY / "selected", 0, 0)
    require(final and frozen and final["source"] == frozen["source"] == source, "Incomplete study")
    selected = {r["id"]: r for r in frozen["conditions"]}
    training, outcomes, starts = {}, {}, {}
    for spec in specs(plan):
        name = spec["id"]
        training[name] = fit(plan, source, spec, final["training"][name], starts)
        row = selected[name]
        require(row["cpu_ns"] == final["training"][name]["cpu_ns"], "Selection CPU time differs")
        outcomes[name] = evaluated(plan, name, row["sha256"], final["evaluation"][name], starts)
        print(f"Verified {name}: {training[name]['games']} training + 200 evaluation", flush=True)
    pair_names = [(f"phase717-mlp-{i:02d}", f"phase717-local-{i:02d}") for i in range(1, 7)]
    pairs = [(outcomes[a], outcomes[b]) for a, b in pair_names]
    comparison = {"score": contrast(plan, [(a["scores"], b["scores"]) for a, b in pairs])}
    for tile in ("2048", "4096"):
        flags = [(a["reached_flags"][tile], b["reached_flags"][tile]) for a, b in pairs]
        comparison[tile] = {
            "effect": contrast(plan, flags),
            "counts_a_b": [[sum(a), sum(b)] for a, b in flags],
        }
    census = [training[a]["cpu_seconds"] - training[b]["cpu_seconds"] for a, b in pair_names]
    max_overrun = max(r["cpu_overrun_seconds"] for r in training.values())
    aligned = (
        max_overrun <= plan["overrun_fraction"] * plan["cpu_seconds"]
        and max(map(abs, census)) <= plan["paired_cpu_gap_seconds"]
    )
    draw(
        training,
        "game_blocks",
        "growth-games.png",
        "Learning score by games",
        "First game of each block",
    )
    draw(
        training,
        "cpu_blocks",
        "growth-cpu.png",
        "Learning score by CPU time",
        "Start of 5 CPU-second block",
    )
    total_games = sum(f["games"] for f in training.values())
    write_json(
        ROOT / "results.json",
        {
            "source": source,
            "training": training,
            "evaluation": outcomes,
            "pairs": pair_names,
            "comparison": comparison,
            "equal_cpu_tolerance_met": aligned,
            "max_overrun_seconds": max_overrun,
            "max_abs_cpu_gap_seconds": max(map(abs, census)),
            "mean_cpu_a_minus_b_seconds": mean(census),
            "evaluation_segment": final["evaluation_segment"],
            "verified": {
                "training_games": total_games,
                "evaluation_games": sum(x["games"] for x in outcomes.values()),
                "replays": total_games + 2400,
                "checkpoints": sum(f["checkpoint_count"] for f in training.values()),
                "unique_starts": len(starts),
            },
        },
    )


if __name__ == "__main__":
    main()
