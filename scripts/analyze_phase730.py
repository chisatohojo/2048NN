"""Paired growth, frozen controls and actual-trajectory exposure from sealed replays."""
# ruff: noqa: E501 -- fixed scope labels.

import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import decode_timing
from learning_2048.afterstate.value import tiles
from learning_2048_phase14.mechanics import PATTERNS
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase720_config import read
from scripts.phase723_learning import indices as addresses
from scripts.phase726_run import ROWS, unpack
from scripts.phase730_guard import ROOT
from scripts.phase730_study import EVALUATION, conditions, verify

MARKS = (512, 1024, 2048, 4096, 8192, 16384)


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
    hits = unpack(cp["address_hits"], np.uint32, (17, 65536))
    ranks = np.array(cp["pattern_rank_counts"], np.uint64)
    assert int(hits.sum()) == 17 * cp["learner"]["steps"]
    return (
        hits,
        ranks,
        {
            "games": m["training_games"],
            "cumulative_cpu_seconds": cp["cumulative_cpu_seconds"],
            "cumulative_updates": cp["learner"]["updates"],
            "visited_address_fraction": float(np.mean(hits > 0)),
        },
    )


def main():
    cpu, wall = time.process_time(), time.perf_counter()
    h = verify()
    rows = conditions(h)
    results = {}
    starts = {}
    high = []
    codes = np.arange(65536)
    code_rank = np.maximum.reduce([(codes // 16**j) % 16 for j in range(4)])
    base_models = {m["lineage"]: m for m in rows if m["arm"] == "D"}
    for model in rows:
        name = model["id"]
        is_d = model["kind"] == "D"
        if is_d:
            train_hits, train_ranks, learning = training_state(model)
            seen = np.zeros((17, 65536), bool)
        else:
            learning = None
        base_hits = unpack(
            read(base_models[model["lineage"]]["checkpoint_path"])["address_hits"],
            np.uint32,
            (17, 65536),
        )
        new_mask = (train_hits > 0) & (base_hits == 0)
        new_refs = 0
        new_high_refs = {str(t): 0 for t in MARKS}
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
                new_visit = new_mask[ROWS[None, :], ids]
                new_refs += int(new_visit.sum())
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
                    new_high_refs[str(tile)] += int(new_visit[mask].sum())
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
                "newly_learned_address_occurrences": new_refs,
                "newly_learned_distinct_addresses_used": int((seen & new_mask).sum()),
                "newly_learned_high_pattern_occurrences": new_high_refs,
                "known_occurrences": known,
                "occurrences": queries,
                "known_fraction": known / queries,
                "distinct_observed": int(seen.sum()),
                "distinct_training_known_addresses": int((seen & (train_hits > 0)).sum()),
                "distinct_unseen_in_training": int(np.count_nonzero(seen & (train_hits == 0))),
                "high_patterns": {
                    t: {
                        "distinct_observed": int(
                            seen[:, code_rank >= int(t).bit_length() - 1].sum()
                        ),
                        "distinct_training_known": int(
                            (
                                seen[:, code_rank >= int(t).bit_length() - 1]
                                & (train_hits[:, code_rank >= int(t).bit_length() - 1] > 0)
                            ).sum()
                        ),
                        "distinct_newly_learned_used": int(
                            (
                                seen[:, code_rank >= int(t).bit_length() - 1]
                                & new_mask[:, code_rank >= int(t).bit_length() - 1]
                            ).sum()
                        ),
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
    assert len(starts) == 200 and sum(r["games"] for r in results.values()) == 1800
    draw = np.random.default_rng(h["bootstrap_seed"]).integers(200, size=(20000, 200))
    mapping = {(m["lineage"], m["arm"]): m["id"] for m in rows}
    series = {
        arm: np.array([results[mapping[b, arm]]["scores"] for b in range(3)], float)
        for arm in ("D", "A", "B")
    }
    comparisons = {}
    for left, right in (("A", "B"), ("D", "A"), ("D", "B")):
        contrasts = {
            "primary": (left, right) == ("A", "B"),
            "score": paired(series[right] - series[left], draw),
            "arrival_differences": {},
        }
        for tile in (2048, 4096, 8192):
            contrasts["arrival_differences"][str(tile)] = paired(
                [
                    np.asarray(results[mapping[b, right]]["flags"][str(tile)], float)
                    - results[mapping[b, left]]["flags"][str(tile)]
                    for b in range(3)
                ],
                draw,
            )
        comparisons[right + "-" + left] = contrasts
    groups = {
        arm: {
            "mean_score": float(series[arm].mean()),
            "by_lineage": series[arm].mean(axis=1).tolist(),
            "arrivals": {
                str(t): {
                    "count": sum(results[mapping[b, arm]]["arrivals"][str(t)] for b in range(3)),
                    "denominator": 600,
                }
                for t in MARKS
            },
        }
        for arm in ("D", "A", "B")
    }
    high_summary = {}
    for model in rows:
        high_summary[model["id"]] = {}
        for tile in MARKS[2:]:
            events = [r for r in high if r["model_id"] == model["id"] and r["tile"] == tile]
            if events:
                high_summary[model["id"]][str(tile)] = {
                    "count": len(events),
                    "mean_arrival_step": float(np.mean([r["step"] for r in events])),
                    "mean_survival_moves": float(np.mean([r["survival_moves"] for r in events])),
                    "mean_after_arrival_merge_score": float(
                        np.mean([r["after_arrival_merge_score"] for r in events])
                    ),
                    "censored_count": sum(r["survival_censored_by_cap"] for r in events),
                }
    diagnosis = {}
    training = read("artifacts/phase729/results.json")["training"]
    for spec in read("artifacts/phase729/registration.json")["specs"]:
        batches = []
        records = list(Store(Path("runs/phase729/study") / spec["id"] / "games").iter_records())
        diagnostics = {
            ref["index"]: row
            for ref, row in Store(
                Path("runs/phase729/study") / spec["id"] / "diagnostics"
            ).iter_records()
        }
        for start in range(0, 500, 100):
            chunk = records[start : start + 100]
            updates = [u for _, r in chunk for u in r["updates"]]
            gs = [r["game"] for _, r in chunk]
            highcounts = {str(t): 0 for t in (1024, 2048)}
            for ref, r in chunk:
                _, after, *_ = verified_replay(
                    r["game"], {"step_cap": 12000}, spec["id"], ref["index"], r["game"]["seed"]
                )
                for t in (1024, 2048):
                    highcounts[str(t)] += int((after.max(axis=1) >= t.bit_length() - 1).sum())
            batches.append(
                {
                    "end_games": 3100 + start,
                    "mean_score": float(np.mean([g["score"] for g in gs])),
                    "mean_moves": float(np.mean([g["step_count"] for g in gs])),
                    "maximum_tile_distribution": {
                        str(t): sum(g["max_tile"] == t for g in gs)
                        for t in sorted({g["max_tile"] for g in gs})
                    },
                    "mean_abs_TD": float(np.mean([u["td_abs"] for u in updates])),
                    "mean_prediction": float(np.mean([u["value"] for u in updates])),
                    "mean_target": float(np.mean([u["target"] for u in updates])),
                    "real_high_afterstates": highcounts,
                    "table_changes": diagnostics[3100 + start],
                }
            )
        diagnosis[spec["id"]] = {"blocks": batches, "learning": training[spec["id"]]}
    write_json(
        ROOT / "training-diagnosis.json",
        {
            "conditions": diagnosis,
            "new_games": 0,
            "scope": "Saved records only; association is not causal mediation",
        },
    )
    write_json(
        ROOT / "results.json",
        {
            "conditions": results,
            "groups": groups,
            "comparisons": comparisons,
            "primary": "B-A",
            "bootstrap_draws": 20000,
            "replays_verified": 1800,
            "common_start_boards": 200,
            "additional_training_games": 0,
            "independent_training_lineages": 3,
            "analysis_cpu_seconds": time.process_time() - cpu,
            "analysis_wall_seconds": time.perf_counter() - wall,
        },
    )
    write_json(
        ROOT / "high-tiles.json",
        {
            "records": high,
            "summary": high_summary,
            "zero_is_not_impossibility": True,
            "censoring": "Survival and postarrival score are restricted by12000-step cap",
        },
    )
    write_json(
        ROOT / "seed-usage-audit.json",
        {
            "evaluation_seeds": h["evaluation_seeds"],
            "formal_evaluation_games": 1800,
            "additional_training_games": 0,
            "new_diagnostic_games": 0,
        },
    )
    fig = Figure(figsize=(9, 5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for b in range(3):
        ax.plot(
            [0, 1, 2],
            [results[mapping[b, a]]["mean_score"] for a in ("D", "A", "B")],
            marker="o",
            label=f"Lineage{b}",
        )
    ax.set_xticks([0, 1, 2], ["Parent3000", "A3500", "B3500"])
    ax.set_ylabel("Independent mean merge score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "performance.png")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
