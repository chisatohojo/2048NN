"""Paired growth, frozen controls and actual-trajectory exposure from sealed replays."""
# ruff: noqa: E501 -- fixed scope labels.

import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import decode_timing, unbinary
from learning_2048.afterstate.value import tiles
from learning_2048_phase14.mechanics import PATTERNS
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase720_config import read
from scripts.phase723_learning import indices as addresses
from scripts.phase726_run import ROWS, unpack
from scripts.phase727_guard import ROOT
from scripts.phase727_study import EVALUATION, conditions, verify

MARKS = (512, 1024, 2048, 4096, 8192, 16384)
STAGES = (500, 1000, 2000, 3000)


def paired(values, draw):
    v = np.asarray(values, float)
    by = v.mean(axis=1)
    shared = v.mean(axis=0)
    center = float(by.mean())
    radius = float(4.3026527299 * by.std(ddof=1) / np.sqrt(3))
    return {
        "mean": center,
        "by_lineage": by.tolist(),
        "per_lineage_seed95": [
            np.quantile(row[draw].mean(axis=1), [0.025, 0.975]).tolist() for row in v
        ],
        "shared_seed95": np.quantile(shared[draw].mean(axis=1), [0.025, 0.975]).tolist(),
        "three_lineage_t95": [center - radius, center + radius],
    }


def training_state(m):
    cp = read(m["checkpoint_path"])
    b = m["lineage"]
    stage = m["training_games"]
    parent = read("artifacts/phase726/registration.json")["specs"][b]["parent"]
    initial = np.frombuffer(
        unbinary(read(Path(parent["path"]).parent / "00000-00000.data")["weights"]), np.float32
    )
    raw = np.frombuffer(unbinary(read(m["path"])["weights"]), np.float32)
    if stage == 500:
        origin = read(f"artifacts/phase726/parent-addresses-{b}.json")
        hits = unpack(origin["hits_uint32_zlib"], np.uint32, (17, 65536))
        ranks = np.array(origin["pattern_rank_counts"], np.uint64)
        cpu = read("artifacts/phase724/results.json")["training"][f"D-{b}"]["cpu_seconds"]
    else:
        hits = unpack(cp["address_hits"], np.uint32, (17, 65536))
        ranks = np.array(cp["pattern_rank_counts"], np.uint64)
        cpu = m["cumulative_cpu_seconds"]
    steps = cp["learner"]["steps"]
    assert cp["learner"]["updates"] == steps and int(hits.sum()) == 17 * steps
    return (
        hits,
        ranks,
        {
            "games": stage,
            "cumulative_cpu_seconds": cpu,
            "cumulative_updates": steps,
            "visited_address_fraction": float(np.mean(hits > 0)),
            "net_weight_difference_from_initial_fraction": float(np.mean(raw != initial)),
            "difference_scope": "Weight inequality is not evidence of never visited; visitation uses actual hit history",
            "weights_bytes": len(raw) * 4,
            "container_bytes": Path(m["path"]).stat().st_size,
            "checkpoint_bytes": Path(m["checkpoint_path"]).stat().st_size,
        },
    )


def main():
    cpu, wall = time.process_time(), time.perf_counter()
    h = verify()
    rows = conditions(h)
    results = {}
    starts = {}
    high = []
    for model in rows:
        name = model["id"]
        is_d = model["kind"] == "D"
        if is_d:
            train_hits, train_ranks, learning = training_state(model)
            seen = np.zeros((17, 65536), bool)
        else:
            learning = None
        games = []
        times = []
        nodes = 0
        gcpu = gwall = 0.0
        board_ranks = np.zeros(18, np.int64)
        pattern_ranks = np.zeros((17, 18), np.uint64)
        known = queries = 0
        coverage_high = {str(t): [0, 0] for t in MARKS}
        records = Store(EVALUATION / name).iter_records()
        for slot, (ref, row) in enumerate(records):
            assert ref["index"] == slot and row["model_sha256"] == model["model_sha256"]
            seed = h["evaluation_seeds"][slot]
            g = row["game"]
            pre, after, score, *_ = verified_replay(g, {"step_cap": 12000}, name, slot, seed)
            assert starts.setdefault(seed, g["start"]["board"]) == g["start"]["board"]
            if is_d:
                assert (
                    row["tie_rng_final"] == np.random.default_rng(seed + 2**40).bit_generator.state
                )
            ns = decode_timing(row)
            assert len(ns) == g["step_count"]
            games.append(g)
            times.append(ns)
            nodes += row["nodes"]
            gcpu += row["cpu_seconds"]
            gwall += row["seconds"]
            board_ranks += np.bincount(np.minimum(after.max(axis=1), 17), minlength=18)
            if is_d:
                ids = addresses(after)
                visited = train_hits[ROWS[None, :], ids] > 0
                seen[ROWS[None, :], ids] = True
                known += int(visited.sum())
                queries += visited.size
                ranks = after[:, PATTERNS].max(axis=2)
                for p in range(17):
                    pattern_ranks[p] += np.bincount(
                        np.minimum(ranks[:, p], 17), minlength=18
                    ).astype(np.uint64)
                for tile in MARKS:
                    mask = ranks >= tile.bit_length() - 1
                    coverage_high[str(tile)][0] += int(visited[mask].sum())
                    coverage_high[str(tile)][1] += int(mask.sum())
            for tile in MARKS[2:]:
                if g["max_tile"] < tile:
                    continue
                step = next(i for i in range(1, len(pre)) if pre[i].max() >= tile.bit_length() - 1)
                high.append(
                    {
                        "model_id": name,
                        "lineage": model.get("lineage"),
                        "training_games": model.get("training_games"),
                        "slot": slot,
                        "seed": seed,
                        "tile": tile,
                        "step": step,
                        "before_board": tiles(pre[step - 1]),
                        "arrival_board": tiles(after[step - 1]),
                        "spawned_board": tiles(pre[step]),
                        "survival_moves": g["step_count"] - step,
                        "arrival_score": int(score[step]),
                        "after_arrival_merge_score": int(g["score"] - score[step]),
                        "final_score": g["score"],
                        "final_max_tile": g["max_tile"],
                        "survival_censored_by_cap": g["end_reason"] == "step_cap",
                    }
                )
        assert len(games) == 200
        ns = np.concatenate(times)
        summary = summarize_games(games)
        arrivals = {str(t): sum(g["max_tile"] >= t for g in games) for t in MARKS}
        distribution = {
            str(t): {
                "count": int(board_ranks[t.bit_length() - 1 :].sum()),
                "denominator": int(board_ranks.sum()),
            }
            for t in MARKS
        }
        coverage = {
            "status": "unconfirmed",
            "reason": "No verified per-address training visit history for legacy; initial-value equality not used",
        }
        if is_d:
            coverage = {
                "scope": "Executed afterstate active17 addresses only; complete search-leaf references not retained or recomputed",
                "known_occurrences": known,
                "occurrences": queries,
                "known_fraction": known / queries,
                "distinct_observed": int(seen.sum()),
                "distinct_unseen_in_training": int(np.count_nonzero(seen & (train_hits == 0))),
                "high_patterns": {
                    t: {
                        "trained_occurrences": v[0],
                        "occurrences": v[1],
                        "fraction": v[0] / v[1] if v[1] else None,
                        "training_occurrences": int(
                            train_ranks[:, int(t).bit_length() - 1 :].sum()
                        ),
                        "training_denominator": int(train_ranks.sum()),
                    }
                    for t, v in coverage_high.items()
                },
            }
        result = {
            **summary,
            "arrivals": arrivals,
            "arrival_rates": {
                t: {"count": v, "denominator": 200, "rate": v / 200} for t, v in arrivals.items()
            },
            "scores": [g["score"] for g in games],
            "flags": {str(t): [int(g["max_tile"] >= t) for g in games] for t in MARKS},
            "mean_inference_ms": float(ns.mean() / 1e6),
            "p95_inference_ms": float(np.percentile(ns, 95) / 1e6),
            "nodes": nodes,
            "cpu_seconds": gcpu,
            "wall_seconds": gwall,
            "learning": learning,
            "coverage": coverage,
            "afterstate_exposure": distribution,
            "model": model,
            "best": int(np.argmax([g["score"] for g in games])),
            "high": [i for i, g in enumerate(games) if g["max_tile"] >= 2048],
        }
        results[name] = result
        print(name, "200 replays and actual-afterstate exposure verified", flush=True)
    assert len(starts) == 200 and sum(r["games"] for r in results.values()) == 3400
    draw = np.random.default_rng(h["bootstrap_seed"]).integers(200, size=(20000, 200))
    mapping = {(m["lineage"], m["training_games"]): m["id"] for m in h["models"]}
    series = {
        n: np.array([results[mapping[b, n]]["scores"] for b in range(3)], float) for n in STAGES
    }
    comparisons = {}
    # The inherited secondary2000-500 is retained; requested adjacent contrasts are descriptive additions.
    for a, b in ((500, 3000), (500, 1000), (1000, 2000), (2000, 3000), (500, 2000)):
        key = f"{b}-{a}"
        r = {
            "primary": (a, b) == (500, 3000),
            "score": paired(series[b] - series[a], draw),
            "arrival_differences": {},
        }
        for tile in (2048, 4096, 8192):
            values = [
                np.asarray(results[mapping[k, b]]["flags"][str(tile)], float)
                - results[mapping[k, a]]["flags"][str(tile)]
                for k in range(3)
            ]
            r["arrival_differences"][str(tile)] = paired(values, draw)
        comparisons[key] = r
    legacy = [results[f"legacy-{i}"] for i in range(5)]
    legacy_score = np.mean([r["scores"] for r in legacy], axis=0)
    reference = {}
    stages = {}
    for n in STAGES:
        group = [results[mapping[b, n]] for b in range(3)]
        pooled = np.mean(series[n], axis=0)
        stages[str(n)] = {
            "mean_score": float(pooled.mean()),
            "by_lineage": [r["mean_score"] for r in group],
            "arrivals": {
                str(t): {
                    "count": sum(r["arrivals"][str(t)] for r in group),
                    "denominator": 600,
                    "rate": sum(r["arrivals"][str(t)] for r in group) / 600,
                }
                for t in MARKS
            },
            "mean_inference_ms": float(np.mean([r["mean_inference_ms"] for r in group])),
            "p95_inference_ms": float(np.mean([r["p95_inference_ms"] for r in group])),
        }
        reference[str(n)] = {
            "score_ratio": float(pooled.mean() / legacy_score.mean()),
            "paired_score_difference": paired(series[n] - legacy_score, draw),
            "mean_inference_ratio": float(
                np.mean([r["mean_inference_ms"] for r in group])
                / np.mean([r["mean_inference_ms"] for r in legacy])
            ),
            "p95_inference_ratio": float(
                np.mean([r["p95_inference_ms"] for r in group])
                / np.mean([r["p95_inference_ms"] for r in legacy])
            ),
            "arrival_differences": {},
        }
        for tile in (2048, 4096, 8192):
            fixed = np.mean([r["flags"][str(tile)] for r in legacy], axis=0)
            values = [np.asarray(r["flags"][str(tile)], float) - fixed for r in group]
            reference[str(n)]["arrival_differences"][str(tile)] = paired(values, draw)
    legacy_summary = {
        "mean_score": float(legacy_score.mean()),
        "model_mean_scores": [r["mean_score"] for r in legacy],
        "sd_across_fixed_model_means": float(np.std([r["mean_score"] for r in legacy], ddof=1)),
        "range_model_means": [
            min(r["mean_score"] for r in legacy),
            max(r["mean_score"] for r in legacy),
        ],
        "mean_inference_ms": float(np.mean([r["mean_inference_ms"] for r in legacy])),
        "p95_inference_ms": float(np.mean([r["p95_inference_ms"] for r in legacy])),
        "arrivals": {
            str(t): {"count": sum(r["arrivals"][str(t)] for r in legacy), "denominator": 1000}
            for t in MARKS
        },
    }
    write_json(
        ROOT / "results.json",
        {
            "conditions": results,
            "stages": stages,
            "comparisons": comparisons,
            "legacy_reference": reference,
            "legacy_summary": legacy_summary,
            "primary": "3000-500",
            "bootstrap_draws": 20000,
            "replays_verified": 3400,
            "common_start_boards": 200,
            "additional_training_games": 0,
            "independent_training_lineages": 3,
            "uncertainty_units": "Shared200 seeds resampled jointly across17; separate three-lineage t df2 reference",
            "multiplicity": "One preregistered primary95%; secondary/descriptive95% not confirmatory multiple tests",
            "analysis_cpu_seconds": time.process_time() - cpu,
            "analysis_wall_seconds": time.perf_counter() - wall,
        },
    )
    high_summary = {}
    for m in rows:
        high_summary[m["id"]] = {}
        for tile in MARKS[2:]:
            events = [r for r in high if r["model_id"] == m["id"] and r["tile"] == tile]
            if events:
                high_summary[m["id"]][str(tile)] = {
                    "count": len(events),
                    "mean_arrival_step": float(np.mean([r["step"] for r in events])),
                    "mean_survival_moves": float(np.mean([r["survival_moves"] for r in events])),
                    "median_survival_moves": float(
                        np.median([r["survival_moves"] for r in events])
                    ),
                    "mean_after_arrival_merge_score": float(
                        np.mean([r["after_arrival_merge_score"] for r in events])
                    ),
                    "censored_count": sum(r["survival_censored_by_cap"] for r in events),
                }
    write_json(
        ROOT / "high-tiles.json",
        {
            "records": high,
            "summary": high_summary,
            "zero_is_not_impossibility": True,
            "postarrival_survival_and_score_are_cap_censored_when_marked": True,
        },
    )
    write_json(
        ROOT / "seed-usage-audit.json",
        {
            "evaluation_seeds": h["evaluation_seeds"],
            "unique_seeds": 200,
            "formal_evaluation_games": 3400,
            "models_per_seed": 17,
            "evaluation_seeds_unused": False,
            "additional_training_games": 0,
            "technical_games": 0,
            "status": "Consumed in Phase727; never unused again",
        },
    )
    for axis_name in ("games", "cpu"):
        fig = Figure(figsize=(10, 5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for b in range(3):
            xs = (
                list(STAGES)
                if axis_name == "games"
                else [results[mapping[b, n]]["learning"]["cumulative_cpu_seconds"] for n in STAGES]
            )
            ax.plot(
                xs,
                [results[mapping[b, n]]["mean_score"] for n in STAGES],
                marker="o",
                label=f"Lineage{b}",
            )
        ax.set(
            xlabel="Cumulative training games"
            if axis_name == "games"
            else "Recorded cumulative training CPU seconds",
            ylabel="Independent mean merge score",
            title="Fixed2-step, frozen models, common200 seeds",
        )
        ax.legend()
        ax.grid(alpha=0.2)
        fig.savefig(ROOT / f"performance-{axis_name}.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
