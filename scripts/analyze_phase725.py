"""All frozen replays, paired factorial effects and preregistered uncertainty units."""

import time

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import decode_timing
from learning_2048.afterstate.value import tiles
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase720_config import read
from scripts.phase725_guard import ROOT
from scripts.phase725_study import EVALUATION, verify


def interval(values, indices, alpha):
    block_means = values.mean(axis=1)
    center = float(block_means.mean())
    shared = values.mean(axis=0)
    draws = shared[indices].mean(axis=1)
    x = 1 - alpha
    critical = np.sqrt(2) * x / np.sqrt(1 - x * x)
    radius = float(critical * block_means.std(ddof=1) / np.sqrt(3))
    return {
        "mean": center,
        "by_block": block_means.tolist(),
        "shared_seed_bootstrap": np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist(),
        "three_blocks_t_df2": [center - radius, center + radius],
        "confidence": 1 - alpha,
    }


def main():
    cpu, wall = time.process_time(), time.perf_counter()
    h = verify()
    results, starts, high = {}, {}, []
    train = read("artifacts/phase724/results.json")["training"]
    for model in h["models"]:
        name = model["id"]
        games, timings = [], []
        nodes = leaves = 0
        gcpu = gwall = 0.0
        rows = list(Store(EVALUATION / name).iter_records())
        assert len(rows) == 200
        for ref, row in rows:
            slot = ref["index"]
            seed = h["evaluation_seeds"][slot]
            assert row["model_sha256"] == model["model_sha256"]
            game = row["game"]
            pre, after, _, _, _ = verified_replay(game, {"step_cap": 12000}, name, slot, seed)
            assert starts.setdefault(seed, game["start"]["board"]) == game["start"]["board"]
            times = decode_timing(row)
            assert len(times) == game["step_count"] and (times >= 0).all()
            games.append(game)
            timings.append(times)
            nodes += row["nodes"]
            leaves += row["leaves"]
            gcpu += row["cpu_seconds"]
            gwall += row["seconds"]
            for tile in (2048, 4096, 8192):
                if game["max_tile"] < tile:
                    continue
                step = next(i for i in range(1, len(pre)) if pre[i].max() >= tile.bit_length() - 1)
                high.append(
                    {
                        "model_id": name,
                        "block": model["spec"]["block"],
                        "slot": slot,
                        "seed": seed,
                        "tile": tile,
                        "step": step,
                        "before_board": tiles(pre[step - 1]),
                        "arrival_board": tiles(after[step - 1]),
                        "spawned_board": tiles(pre[step]),
                        "survival_moves": game["step_count"] - step,
                        "final_score": game["score"],
                        "final_max_tile": game["max_tile"],
                    }
                )
        ns = np.concatenate(timings)
        summary = summarize_games(games)
        results[name] = {
            **summary,
            "scores": [g["score"] for g in games],
            "arrivals_rates": {
                k: {"count": v, "denominator": 200, "rate": v / 200}
                for k, v in summary["arrivals"].items()
            },
            "mean_inference_ms": float(ns.mean() / 1e6),
            "p95_inference_ms": float(np.percentile(ns, 95) / 1e6),
            "nodes": nodes,
            "leaves": leaves,
            "cpu_seconds": gcpu,
            "wall_seconds": gwall,
            "model_sha256": model["model_sha256"],
            "model_bytes": len(__import__("base64").b64decode(read(model["path"])["weights"])),
            "training": train[name],
            "best": int(np.argmax([g["score"] for g in games])),
            "high": [i for i, g in enumerate(games) if g["max_tile"] >= 2048],
        }
        print(name, "200 replays verified", flush=True)
    assert len(starts) == 200
    scores = {c: np.array([results[f"{c}-{b}"]["scores"] for b in range(3)], float) for c in "ABCD"}
    a, b, c, d = (scores[k] for k in "ABCD")
    effects = {
        "representation": ((c - a) + (d - b)) / 2,
        "learning": ((b - a) + (d - c)) / 2,
        "interaction": (d - c) - (b - a),
        "B-A": b - a,
        "D-C": d - c,
        "C-A": c - a,
        "D-B": d - b,
        "D-A": d - a,
    }
    indices = np.random.default_rng(h["bootstrap_seed"]).integers(200, size=(20000, 200))
    contrasts = {}
    for name, values in effects.items():
        primary = name in ("representation", "learning", "interaction")
        r = {"primary": primary, "descriptive95": interval(values, indices, 0.05)}
        if primary:
            r["bonferroni98_333333"] = interval(values, indices, 0.05 / 3)
            r["adjusted_shared_seed_excludes_zero"] = bool(
                np.prod(r["bonferroni98_333333"]["shared_seed_bootstrap"]) > 0
            )
            r["adjusted_three_block_excludes_zero"] = bool(
                np.prod(r["bonferroni98_333333"]["three_blocks_t_df2"]) > 0
            )
        contrasts[name] = r
    cells = {}
    optimizer = read("artifacts/phase723/technical.json")
    for cell in "ABCD":
        group = [results[f"{cell}-{block}"] for block in range(3)]
        pooled_times = np.concatenate(
            [
                decode_timing(row)
                for block in range(3)
                for _, row in Store(EVALUATION / f"{cell}-{block}").iter_records()
            ]
        )
        cells[cell] = {
            "mean_score": float(scores[cell].mean()),
            "by_block": [r["mean_score"] for r in group],
            "arrivals": {
                str(t): {
                    "count": sum(r["arrivals"][str(t)] for r in group),
                    "denominator": 600,
                    "rate": sum(r["arrivals"][str(t)] for r in group) / 600,
                }
                for t in (512, 1024, 2048, 4096, 8192)
            },
            "mean_inference_ms": float(pooled_times.mean() / 1e6),
            "p95_inference_ms": float(np.percentile(pooled_times, 95) / 1e6),
            "training_games": 1500,
            "training_cpu_seconds": sum(train[f"{cell}-{i}"]["cpu_seconds"] for i in range(3)),
            "training_wall_seconds": sum(train[f"{cell}-{i}"]["wall_seconds"] for i in range(3)),
            "training_moves": sum(train[f"{cell}-{i}"]["steps"] for i in range(3)),
            "training_updates": sum(train[f"{cell}-{i}"]["updates"] for i in range(3)),
            "optimizer_bytes_per_model": optimizer[cell]["optimizer_bytes"],
            "model_bytes_per_model": group[0]["model_bytes"],
            "evaluation_cpu_seconds": sum(r["cpu_seconds"] for r in group),
        }
    write_json(
        ROOT / "high-tiles.json", {"records": high, "zero_count_does_not_imply_impossibility": True}
    )
    write_json(
        ROOT / "seed-usage-audit.json",
        {
            "evaluation_seeds": h["evaluation_seeds"],
            "unique_evaluation_seeds": 200,
            "models_per_seed": 12,
            "formal_evaluation_games": 2400,
            "evaluation_seeds_unused": False,
            "additional_training_games": 0,
            "technical_games": 0,
            "common_start_boards_verified": 200,
            "model_sha256": {m["id"]: m["model_sha256"] for m in h["models"]},
            "history": "Phase723/724 reserved only; consumed in Phase725; never unused again",
        },
    )
    write_json(
        ROOT / "results.json",
        {
            "conditions": results,
            "cells": cells,
            "contrasts": contrasts,
            "replays_verified": 2400,
            "common_start_boards": 200,
            "additional_training_games": 0,
            "independent_training_blocks": 3,
            "bootstrap_draws": 20000,
            "multiplicity": h["multiplicity"],
            "units": (
                "Shared seeds resampled jointly across all12; "
                "separate independent3-block t df2 reference"
            ),
            "interpretation": (
                "Exploratory three-block study; learning-method package includes "
                "optimizer, target and frequency"
            ),
            "comparison_budget": (
                "Same500 training games, fixed2-step inference; "
                "neither equal training CPU nor equal inference CPU"
            ),
            "analysis_cpu_seconds": time.process_time() - cpu,
            "analysis_wall_seconds": time.perf_counter() - wall,
        },
    )
    fig = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for block in range(3):
        ax.plot(
            list("ABCD"),
            [results[f"{cell}-{block}"]["mean_score"] for cell in "ABCD"],
            marker="o",
            label=f"Block {block}",
        )
    ax.set(
        xlabel="A local Replay / B local online / C tuple Replay / D tuple online",
        ylabel="Independent mean merge score",
        title="Phase7.25: common200 seeds, frozen500-game models",
    )
    ax.legend()
    fig.savefig(ROOT / "performance.png", dpi=150)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    main()
