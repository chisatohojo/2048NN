"""Verify every stored training game, freeze models, and plot epsilon-greedy learning."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.local_value import unpack
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from scripts.analyze_phase710 import update_summary
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import pointer, summarize_games
from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import sha
from scripts.phase710_config import require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase717_learning import journal
from scripts.phase719_learning import FastLocalLearner
from scripts.phase720_config import ROOT, STUDY, registered, specs
from scripts.phase720_learning import replay_experience


def fit(plan, source, spec, index):
    name = spec["id"]
    root = STUDY / name
    identity = checkpoint_identity(plan, spec, source)
    intervals, receipt = journal(root, identity)
    require(
        receipt == pair(STUDY / "training-index", index, 0)["receipt"]
        and receipt["status"] == "complete",
        "Training clock/index differs",
    )
    games, updates, pointers, series, diagnostics = [], [], [], [], []
    steps = high = previous_cpu = previous_wall = 0
    last = ref = None
    for ref, row in checkpoint_rows(root, identity):
        require(
            row["implementation"] == plan["implementation"],
            "Implementation changed during learning",
        )
        for offset, entry in enumerate(row["games"]):
            slot = len(games)
            game = entry["game"]
            _, after, _, _, _ = verified_replay(game, plan, name, slot, spec["game_seeds"][slot])
            steps += game["step_count"]
            high += int(np.count_nonzero(after.max(axis=1) >= 10))
            require(
                entry["steps"] == steps
                and entry["afterstates_ge1024"] == high
                and previous_cpu <= entry["cpu_ns"] <= receipt["cpu_ns"]
                and previous_wall <= entry["wall_ns"] <= receipt["wall_ns"],
                "Game accounting differs",
            )
            previous_cpu, previous_wall = entry["cpu_ns"], entry["wall_ns"]
            games.append(game)
            pointers.append([ref["index"], offset])
            series.append(
                {
                    "game": slot + 1,
                    "seed": str(game["seed"]),
                    "score": game["score"],
                    "max_tile": game["max_tile"],
                    "moves": game["step_count"],
                    "steps": steps,
                    "updates": entry["updates"],
                    "syncs": entry["syncs"],
                    "cpu_seconds": entry["cpu_ns"] / 1e9,
                    "wall_seconds": entry["wall_ns"] / 1e9,
                }
            )
        for update in row["updates"]:
            require(
                update["update"] == len(updates) + 1
                and update["step"] == plan["warmup"] + len(updates) * plan["update_every"]
                and all(
                    np.isfinite(update[k]).all()
                    for k in ("loss", "td_abs", "gradient_l2", "value", "target")
                ),
                "TD order or finite-value check differs",
            )
            updates.append(update)
        state = row["learner"]
        require(
            row["active"] is None
            and state["steps"] == steps
            and state["updates"] == len(updates)
            and state["syncs"] == len(updates) // plan["sync_every"]
            and state["replay"]["size"] == min(plan["capacity"], steps),
            "Checkpoint counters differ",
        )
        unpack(unbinary(state["online"]))
        unpack(unbinary(state["target"]))
        diagnostics.append(
            {
                "games": row["complete_games"],
                "cpu_seconds": row["cpu_ns"] / 1e9,
                "local": row["local_diagnostics"],
                "replay": row["buffer_high_tiles"],
            }
        )
        last = row
    require(
        len(games) == 3000
        and receipt["games"] == 3000
        and steps == receipt["steps"]
        and len(updates) == receipt["updates"]
        and receipt["checkpoint_sha256"] == ref["sha256"],
        "Final lineage is incomplete",
    )
    restored = FastLocalLearner(spec, plan)
    restored.restore(last["learner"])
    require(
        restored.online.weights() == unbinary(last["learner"]["online"])
        and restored.target.weights() == unbinary(last["learner"]["target"])
        and replay_experience(restored) == last["buffer_high_tiles"],
        "Complete final state does not restore",
    )
    models = []
    for count in plan["save_games"]:
        row = pair(root / "milestones", count, 0)
        require(
            row is not None
            and row["training_games"] == count
            and row["identity"] == identity
            and row["implementation"] == plan["implementation"],
            "Missing frozen milestone",
        )
        raw = unbinary(row["weights"])
        require(checksum(raw) == row["sha256"], "Milestone model hash differs")
        unpack(raw)
        if count == 3000:
            require(
                row["sha256"] == receipt["final_sha256"] == checksum(restored.online.weights()),
                "Final model differs",
            )
        file = root / "milestones" / f"{count:05d}-00000.data"
        models.append(
            {
                "id": row["id"],
                "lineage": name,
                "training_games": count,
                "path": file.as_posix(),
                "container_sha256": sha(file.read_bytes()),
                "model_sha256": row["sha256"],
                "cpu_seconds": row["cpu_ns"] / 1e9,
            }
        )
    require(models[0]["model_sha256"] == checksum(restored.initial), "Initialization was not fresh")
    blocks = []
    for start in range(0, 3000, 100):
        subset = games[start : start + 100]
        blocks.append(
            {
                "end_game": start + 100,
                "cpu_seconds": series[start + 99]["cpu_seconds"],
                "wall_seconds": series[start + 99]["wall_seconds"],
                **summarize_games(subset),
            }
        )
    high_games = [
        pointer(g, i, role="training") for i, g in enumerate(games) if g["max_tile"] >= 1024
    ]
    best = max(range(3000), key=lambda i: games[i]["score"])
    with (ROOT / f"{name}-games.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)
    return {
        "games": 3000,
        "steps": steps,
        "updates": len(updates),
        "syncs": receipt["syncs"],
        "cpu_seconds": receipt["cpu_ns"] / 1e9,
        "wall_seconds": receipt["wall_ns"] / 1e9,
        "peak_rss_bytes": receipt["peak_rss_bytes"],
        "bytes": bytes_used(root),
        "archive": summarize_games(games),
        "blocks": blocks,
        "td": update_summary(updates),
        "nonfinite": 0,
        "models": models,
        "training_index": pointers,
        "diagnostics": diagnostics,
        "best": pointer(games[best], best, role="training"),
        "high_tiles": high_games,
        "final_checkpoint": {
            "root": (root / "checkpoints").as_posix(),
            "ref": ref,
            "next_game_seed": last["next_game_seed"],
            "next_game": 3000,
            "cpu_ns": receipt["cpu_ns"],
            "wall_ns": receipt["wall_ns"],
            "all_learning_state_preserved": True,
            "future_reserved_games": 2000,
        },
        "intervals": intervals,
        "replays_verified": 3000,
        "independent_performance_measured": False,
    }


def plots(results):
    for axis, filename, label in (
        ("end_game", "growth-games", "Completed training games"),
        ("cpu_seconds", "growth-cpu", "Cumulative training CPU seconds"),
    ):
        fig = Figure(figsize=(10, 5.5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for name, row in results.items():
            ax.plot(
                [b[axis] for b in row["blocks"]],
                [b["mean_score"] for b in row["blocks"]],
                marker=".",
                label=name.rsplit("-", 1)[-1].upper(),
            )
        ax.set(
            xlabel=label,
            ylabel="Mean score per 100 training games",
            title="Phase 7.20: epsilon-greedy learning (epsilon=0.1)",
        )
        ax.grid(alpha=0.25)
        ax.legend(title="Independent lineage")
        for extension in ("png", "svg", "pdf"):
            fig.savefig(ROOT / f"{filename}.{extension}", dpi=160)


def main():
    plan, source = registered()
    final = pair(STUDY / "final", 0, 0)
    require(final is not None and final["source"] == source, "Formal learning not complete")
    results = {}
    for index, spec in enumerate(specs(plan)):
        results[spec["id"]] = fit(plan, source, spec, index)
        print(f"Replayed {spec['id']}: 3000/3000", flush=True)
    require(
        len({r["models"][0]["model_sha256"] for r in results.values()}) == 3,
        "Initializations overlap",
    )
    data = {
        "source": source,
        "training": results,
        "formal_training_games": 9000,
        "replays_verified": 9000,
        "independent_evaluation_games": 0,
        "technical_games": 72,
        "independent_performance_measured": False,
        "behavior": "Neural-1 + epsilon=0.1",
    }
    plots(results)
    write_json(ROOT / "results.json", data)
    locals_ = [m for row in results.values() for m in row["models"] if m["training_games"] > 0]
    controls = plan["evaluation"]["first_generation_controls"]
    for model in controls:
        require(
            sha(Path(model["path"]).read_bytes()) == model["sha256"],
            "Fixed reference control changed",
        )
    evaluation = plan["evaluation"]
    seeds = list(range(evaluation["seed_start"], evaluation["seed_start"] + 200))
    write_json(
        ROOT / "phase721-handoff.json",
        {
            "preregistration_source": source,
            "training_phase": "7.20",
            "evaluation_phase": "7.21",
            "evaluation_started": False,
            "evaluation_conditions": evaluation,
            "evaluation_seeds": seeds,
            "evaluation_seeds_sha256": sha(json.dumps(seeds).encode()),
            "local_models": locals_,
            "fixed_first_generation_models": controls,
            "conditions": 14,
            "planned_evaluation_games": 2800,
            "evaluation_games_executed": 0,
            "all_twelve_models": [m for row in results.values() for m in row["models"]],
            "final_checkpoints": {k: v["final_checkpoint"] for k, v in results.items()},
            "cost_ledger": "artifacts/phase720/closure.json",
            "training_cpu_seconds": sum(r["cpu_seconds"] for r in results.values()),
            "training_wall_seconds": sum(r["wall_seconds"] for r in results.values()),
            "model_selection": "all preregistered milestones, no score selection",
        },
    )


if __name__ == "__main__":
    main()
