"""Full replay, paired seed statistics and frozen-generation comparisons."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import decode_timing
from learning_2048.afterstate.value import tiles
from learning_2048.gen2.live_archive import pair
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase75_analyze import paired_delta
from scripts.phase721_guard import ROOT
from scripts.phase721_study import EVALUATION, verify


def main():
    handoff = verify()
    names = [r["id"] for r in handoff["local_models"]] + [f"legacy-{i}" for i in range(5)]
    expected = [r["model_sha256"] for r in handoff["local_models"]]
    expected += [r["sha256"] for r in handoff["fixed_first_generation_models"]]
    results, starts, high = {}, {}, []
    for name, checksum in zip(names, expected, strict=True):
        games, times = [], []
        nodes = 0
        cpu = wall = 0.0
        for slot, seed in enumerate(handoff["evaluation_seeds"]):
            row = pair(EVALUATION / name, slot, 0)
            assert row["model_sha256"] == checksum
            game = row["game"]
            if not name.startswith("legacy"):
                assert (
                    row["tie_rng_final"] == np.random.default_rng(seed + 2**40).bit_generator.state
                )
            pre, after, _, _, _ = verified_replay(game, {"step_cap": 12000}, name, slot, seed)
            assert starts.setdefault(seed, game["start"]["board"]) == game["start"]["board"]
            games.append(game)
            times.append(decode_timing(row))
            nodes += row["nodes"]
            cpu += row["cpu_seconds"]
            wall += row["seconds"]
            for tile in (2048, 4096, 8192):
                if game["max_tile"] < tile:
                    continue
                step = next(i for i in range(1, len(pre)) if pre[i].max() >= tile.bit_length() - 1)
                high.append(
                    {
                        "model_id": name,
                        "lineage": name.split("-")[2] if not name.startswith("legacy") else None,
                        "training_games": int(name.rsplit("-", 1)[1])
                        if not name.startswith("legacy")
                        else None,
                        "seed": seed,
                        "slot": slot,
                        "tile": tile,
                        "step": step,
                        "before_board": tiles(pre[step - 1]),
                        "arrival_board": tiles(after[step - 1]),
                        "spawned_board": tiles(pre[step]),
                        "final_max_tile": game["max_tile"],
                        "final_score": game["score"],
                        "survival_moves": game["step_count"] - step,
                        "role": "first-generation" if name.startswith("legacy") else "local",
                    }
                )
        ns = np.concatenate(times)
        result = summarize_games(games)
        result.update(
            scores=[g["score"] for g in games],
            flags={str(t): [int(g["max_tile"] >= t) for g in games] for t in (2048, 4096, 8192)},
            mean_inference_ms=float(ns.mean() / 1e6),
            p95_inference_ms=float(np.percentile(ns, 95) / 1e6),
            nodes=nodes,
            cpu_seconds=cpu,
            wall_seconds=wall,
            model_sha256=checksum,
            best=int(np.argmax([g["score"] for g in games])),
            high=[i for i, g in enumerate(games) if g["max_tile"] >= 2048],
        )
        results[name] = result
        print(f"{name}: all 200 replays verified", flush=True)
    config = handoff["evaluation_conditions"]
    rng = np.random.default_rng(config["bootstrap_seed"])
    indices = rng.integers(200, size=(config["bootstrap_draws"], 200))
    contrasts = {}
    for before, following in ((1000, 2000), (2000, 3000), (1000, 3000)):
        contrasts[f"{before}-{following}"] = {}
        for metric in ("scores", "2048", "4096"):
            series = []
            by = {}
            for lineage in "abc":
                a, b = [
                    results[f"phase720-local-{lineage}-games-{count}"]
                    for count in (before, following)
                ]
                x, y = (
                    (a["scores"], b["scores"])
                    if metric == "scores"
                    else (a["flags"][metric], b["flags"][metric])
                )
                by[lineage] = paired_delta(x, y, indices)
                series.append(np.asarray(y, dtype=float) - x)
            means = np.mean(series, axis=1)
            center = float(means.mean())
            radius = float(4.3026527299 * means.std(ddof=1) / np.sqrt(3))
            contrasts[f"{before}-{following}"][metric] = {
                "by_lineage": by,
                "shared_seed": paired_delta(np.zeros(200), np.mean(series, axis=0), indices),
                "independent_three_lineage_reference_t95": [center - radius, center + radius],
            }
    controls = [results[f"legacy-{i}"] for i in range(5)]
    reference = {}
    for count in (1000, 2000, 3000):
        local = [results[f"phase720-local-{c}-games-{count}"] for c in "abc"]
        base_score = np.mean([r["scores"] for r in controls], axis=0)
        local_score = np.mean([r["scores"] for r in local], axis=0)
        reference[str(count)] = {
            "score_ratio": float(local_score.mean() / base_score.mean()),
            "paired_score_difference": paired_delta(base_score, local_score, indices),
            "mean_inference_ratio": float(
                np.mean([r["mean_inference_ms"] for r in local])
                / np.mean([r["mean_inference_ms"] for r in controls])
            ),
            "p95_inference_ratio": float(
                np.mean([r["p95_inference_ms"] for r in local])
                / np.mean([r["p95_inference_ms"] for r in controls])
            ),
            "arrival_differences": {
                t: paired_delta(
                    np.mean([r["flags"][t] for r in controls], axis=0),
                    np.mean([r["flags"][t] for r in local], axis=0),
                    indices,
                )
                for t in ("2048", "4096", "8192")
            },
        }
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for c in "abc":
        ax.plot(
            [1000, 2000, 3000],
            [results[f"phase720-local-{c}-games-{n}"]["mean_score"] for n in (1000, 2000, 3000)],
            marker="o",
            label=c.upper(),
        )
    ax.set(
        xlabel="Training games",
        ylabel="Independent Neural-2 mean score",
        title="Phase 7.21: frozen models, common 200 seeds",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(ROOT / "performance.png", dpi=160)
    write_json(
        ROOT / "high-tiles.json",
        {
            "records": high,
            "rare_event_caution": "Counts are limited; zero does not imply impossibility.",
        },
    )
    write_json(
        ROOT / "results.json",
        {
            "conditions": results,
            "contrasts": contrasts,
            "reference": reference,
            "primary": "1000-3000",
            "replays_verified": 2800,
            "common_start_boards": len(starts),
            "training_games": 0,
            "first_generation_model_mean_scores": [r["mean_score"] for r in controls],
            "first_generation_summary": {
                "mean": float(np.mean([r["mean_score"] for r in controls])),
                "sd_across_fixed_five_models": float(np.std([r["mean_score"] for r in controls])),
                "range": [
                    min(r["mean_score"] for r in controls),
                    max(r["mean_score"] for r in controls),
                ],
            },
            "uncertainty_units": "shared 200 seeds; separate three independent training lineages",
            "comparison_budget": (
                "fixed two-step common-seed comparison; training and inference budgets differ"
            ),
        },
    )


if __name__ == "__main__":
    main()
