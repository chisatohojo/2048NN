"""Verify the Phase 7.16 archive and summarize paired outcomes."""

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import decode_timing, unbinary
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import layout, pair
from scripts.analyze_phase710 import small_summary, update_summary
from scripts.analyze_phase713 import contrast, verified_replay
from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase710_config import require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase716_config import ROOT, STUDY, evaluation_seeds, registered, specs
from scripts.phase716_learning import final_parameters


def summarize_games(games):
    summary = small_summary(games)
    tops = [g["max_tile"] for g in games]
    summary["maximum_tile"] = max(tops)
    summary["arrivals"] = {
        str(mark): sum(t >= mark for t in tops) for mark in (512, 1024, 2048, 4096, 8192)
    }
    return summary


def fit(plan, source, spec, profile, starts):
    name = spec["id"]
    model = STUDY / name
    identity = checkpoint_identity(plan, spec, source)
    index, high, checkpoints, games, updates, blocks = [], [], [], [], [], []
    steps = 0
    for ref, row in checkpoint_rows(model, identity):
        require(row["architecture"] == spec["architecture"], "Wrong training architecture")
        for offset, item in enumerate(row["games"]):
            slot = len(games)
            game = item["game"]
            seed = spec["game_seeds"][slot]
            verified_replay(game, plan, name, slot, seed)
            board = game["start"]["board"]
            require(starts.setdefault(seed, board) == board, "Training common start differs")
            steps += game["step_count"]
            require(item["cumulative_steps"] == steps, "Checkpoint cumulative moves differ")
            games.append(game)
            index.append([ref["index"], offset])
            if game["max_tile"] >= 1024:
                high.append(pointer(game, slot, role="training"))
            if len(games) % 100 == 0:
                blocks.append({"last_game": len(games), **summarize_games(games[-100:])})
        for item in row["updates"]:
            ordinal = len(updates)
            require(
                item["update"] == ordinal + 1
                and item["step"] == plan["warmup"] + ordinal * plan["update_every"]
                and all(
                    np.isfinite(item[key]).all()
                    for key in ("loss", "td_abs", "value", "target", "gradient_l2")
                ),
                "Training update sequence or numeric diagnostics differ",
            )
            updates.append(item)
        last = row["learner"]
        active = len(unbinary(row["active"]["tape"])) if row["active"] else 0
        require(
            last["updates"] == len(updates)
            and last["steps"] == steps + active
            and last["syncs"] == len(updates) // plan["sync_every"]
            and last["replay"]["size"] == min(plan["capacity"], steps + active),
            "Training checkpoint counters differ",
        )
        checkpoints.append(
            {
                "ordinal": ref["index"],
                "completed_games": row["complete_games"],
                "updates": len(updates),
                "weight_l2": row["weight_l2_from_initial"],
                "local": row["local_diagnostics"],
                "td": update_summary(row["updates"]),
                "sha256": ref["sha256"],
            }
        )
    _, final_sha = final_parameters(STUDY, plan, spec, source)
    require(
        len(games) == plan["training_games"] == profile["games"]
        and row["active"] is None
        and steps == profile["steps"]
        and len(updates) == profile["updates"]
        and checksum(unbinary(last["online"])) == final_sha == profile["final_sha256"],
        "Training inventory or frozen model differs",
    )
    best = max(range(len(games)), key=lambda i: games[i]["score"])
    return {
        **profile,
        "architecture": spec["architecture"],
        "pair": spec["pair"],
        "archive": summarize_games(games),
        "training_index": index,
        "best": pointer(games[best], best, role="training"),
        "high_tiles": high,
        "checkpoints": checkpoints,
        "hundred_game_blocks": blocks,
        "td": update_summary(updates),
        "non_finite_updates": 0,
        "update_ms_p50_p75_p95": (
            np.percentile([row["elapsed_ns"] for row in updates], [50, 75, 95]) / 1e6
        ).tolist(),
        "action_ms_per_move": 1000 * profile["action_seconds"] / steps,
        "bytes": bytes_used(model),
        "weight_bytes": len(unbinary(last["online"])),
    }


def pointer(game, slot, *, role):
    return {
        "slot": slot,
        "max_tile": game["max_tile"],
        "score": game["score"],
        "condition": game["individual_id"],
        "role": role,
        "step_reached": next(
            (m["step"] for m in game["milestones"] if m["tile"] == game["max_tile"]), 0
        ),
    }


def evaluate_record(plan, name, sha_, starts, profile):
    seeds = evaluation_seeds(plan)
    root = STUDY / "evaluation"
    require(layout(root, name) == [(i, 0) for i in range(len(seeds))], "Evaluation layout differs")
    games, timing, high = [], [], []
    nodes = leaves = 0
    for slot, seed in enumerate(seeds):
        row = pair(root / name, slot, 0)
        game = row["game"]
        require(row["model_sha256"] == sha_ == profile["model_sha256"], "Evaluation weights differ")
        verified_replay(game, plan, name, slot, seed)
        board = game["start"]["board"]
        require(starts.setdefault(seed, board) == board, "Evaluation common start differs")
        require(
            row["tie_rng_final"] == np.random.default_rng(seed + 2**40).bit_generator.state,
            "Search altered the tie RNG",
        )
        timings = decode_timing(row)
        require(
            len(timings) == game["step_count"] and np.all(timings > 0), "Invalid inference timings"
        )
        nodes += row["nodes"]
        leaves += row["leaves"]
        games.append(game)
        timing.append(timings)
        if game["max_tile"] >= 1024:
            high.append(pointer(game, slot, role="independent"))
    timings = np.concatenate(timing)
    require(
        len(timings) == profile["steps"] and len(games) == profile["games"],
        "Evaluation totals differ",
    )
    best = max(range(len(games)), key=lambda i: games[i]["score"])
    return {
        **summarize_games(games),
        "scores": [g["score"] for g in games],
        "reached_flags": {str(t): [int(g["max_tile"] >= t) for g in games] for t in (2048, 4096)},
        "best": pointer(games[best], best, role="independent"),
        "high_tiles": high,
        "mean_inference_ms": float(timings.mean() / 1e6),
        "p95_inference_ms": float(np.percentile(timings, 95) / 1e6),
        "nodes": nodes,
        "neural_leaves": leaves,
        "mean_nodes": nodes / len(timings),
        "seconds": profile["seconds"],
        "bytes": bytes_used(root / name),
    }


def growth(fits):
    with mpl.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig = Figure(figsize=(12, 4.2), dpi=140, layout="constrained")
        FigureCanvasAgg(fig)
        fig.suptitle("Phase 7.16 | Training score in 100-game blocks", fontweight="bold")
        axes = fig.subplots(1, 3, sharex=True, sharey=True)
        for spec in fits.values():
            ax = axes[spec["pair"] - 1]
            local = spec["architecture"] == "local"
            blocks = spec["hundred_game_blocks"]
            ax.plot(
                [r["last_game"] for r in blocks],
                [r["mean_score"] for r in blocks],
                marker="o",
                color="#247c64" if local else "#566c9a",
                label="B · Shared local" if local else "A · MLP",
            )
            ax.set_title(f"Pair {spec['pair']}")
        for ax in axes:
            ax.grid(axis="y", alpha=0.2)
            ax.set_xlabel("Completed training games")
        axes[0].set_ylabel("Mean merged score")
        axes[0].legend(frameon=False)
        with (ROOT / "growth.png").open("xb") as stream:
            fig.savefig(stream, format="png")


def main():
    plan, source = registered()
    final = pair(STUDY / "final", 0, 0)
    selected = pair(STUDY / "selected", 0, 0)
    require(
        final and selected and final["source"] == selected["source"] == source,
        "Formal archive incomplete",
    )
    frozen = {item["id"]: item["sha256"] for item in selected["conditions"]}
    require(
        len(frozen) == 12 and frozen.keys() == final["evaluation"].keys(), "Wrong frozen ensemble"
    )
    fits, outcomes, starts = {}, {}, {}
    for spec in specs(plan):
        name = spec["id"]
        fits[name] = fit(plan, source, spec, final["training"][name], starts)
        for depth in (1, 2):
            condition = f"{name}-neural{depth}"
            require(
                fits[name]["final_sha256"] == frozen[condition],
                "Evaluator weights differ from training",
            )
            outcomes[condition] = evaluate_record(
                plan, condition, frozen[condition], starts, final["evaluation"][condition]
            )
        print(f"Verified {name}: 1000 training + 400 evaluation", flush=True)

    def comparison(a, b):
        game_pairs = [(outcomes[a(i)], outcomes[b(i)]) for i in (1, 2, 3)]
        payload = {
            "score": contrast(plan, [(x["scores"], y["scores"]) for x, y in game_pairs], 200)
        }
        for t in ("2048", "4096"):
            series = [(x["reached_flags"][t], y["reached_flags"][t]) for x, y in game_pairs]
            payload[t] = {
                "differences": contrast(plan, series, 200),
                "counts_a_b": [[sum(x), sum(y)] for x, y in series],
            }
        return payload

    checks = {
        f"neural{depth}_B_minus_A": comparison(
            lambda i, depth=depth: f"phase716-mlp-{i}-neural{depth}",
            lambda i, depth=depth: f"phase716-local-{i}-neural{depth}",
        )
        for depth in (1, 2)
    }
    for architecture in ("mlp", "local"):
        checks[f"{architecture}_neural2_minus_neural1"] = comparison(
            lambda i, architecture=architecture: f"phase716-{architecture}-{i}-neural1",
            lambda i, architecture=architecture: f"phase716-{architecture}-{i}-neural2",
        )
    growth(fits)
    write_json(
        ROOT / "results.json",
        {
            "source": source,
            "training": fits,
            "evaluation": outcomes,
            "comparisons": checks,
            "verified": {
                "training_games": 6000,
                "evaluation_games": 2400,
                "replays": 8400,
                "common_starts": len(starts),
                "checkpoints": sum(len(x["checkpoints"]) for x in fits.values()),
            },
        },
    )


if __name__ == "__main__":
    main()
