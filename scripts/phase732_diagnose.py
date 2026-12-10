"""Read-only streaming diagnosis; no Game creation, rollout, or learner updates."""

# ruff: noqa: E501
import sys
import time
from pathlib import Path

import numpy as np

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.search import next_choices, spawn_tree
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase712_replay import features, replay
from scripts.phase720_config import read
from scripts.phase723_learning import indices, search, tuple_predict
from scripts.phase726_run import unpack
from scripts.phase732_guard import ROOT, phase_seconds, research_seconds


def register():
    models = read("artifacts/phase731/evaluation-plan.json")["models"]
    bs = [
        m for m in read("artifacts/phase729/phase730-handoff.json")["models"] if m.get("arm") == "B"
    ]
    for m in models + bs:
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
    post = 1.2 * read(ROOT / "protection-before-resources.json")["seconds"]
    gate = {
        "research_forecast_seconds": 1200,
        "phase_forecast_seconds": phase_seconds() + 1200 + post + 600,
        "rss_forecast_bytes": 800000000,
        "artifact_forecast_bytes": 100000000,
        "reserve_included_seconds": 300,
        "model_applications_max": 720,
        "new_training_games": 0,
        "new_evaluation_games": 0,
        "new_diagnostic_games": 0,
    }
    gate["passed"] = gate["phase_forecast_seconds"] <= 6900
    write_json(ROOT / "budget-gate.json", gate)
    write_json(
        ROOT / "registration.json",
        {
            "models": models,
            "B_reference_models": bs,
            "data": ["runs/phase731/study", "runs/phase731/evaluation"],
            "sampling_seed": 732000001,
            "strata_max_rank": [8, 9, 10, 11, 12, 17],
            "samples_per_role_stratum": 4,
            "max_samples": 48,
            "sampling": "Streaming reservoir across actual afterstates, separate training/evaluation strata; empty strata remain empty",
            "metrics": [
                "visit coverage",
                "rank/empty/legal/location distributions",
                "fixed-board V and Q1/Q2/action rank",
                "realized future merge/1024 excluding current reward",
                "weights/TD/targets",
            ],
            "missing_history": "Numerical changes are interval masks where recorded; lifetime change counts and signed cumulative per-address TD are unknown",
            "virtual_leaf_scope": "Only fixed samples; never counted as real experience",
            "policy_caveat": "Realized continuation is historical-policy and realized-spawn dependent, not optimal or counterfactual value",
        },
    )
    write_json(
        ROOT / "diagnostic-seed-ledger.json",
        {
            "consumed_historical_evaluation_seeds": read("artifacts/phase731/registration.json")[
                "evaluation_seeds"
            ],
            "future_unused_confirmation_eligible": False,
            "new_game_seeds": [],
            "sampling_seed": 732000001,
        },
    )


def diagnose():
    assert read(ROOT / "budget-gate.json")["passed"]
    reg = read(ROOT / "registration.json")
    models = reg["models"] + reg["B_reference_models"]
    cpu = time.process_time()
    wall = time.perf_counter()
    coverage = {}
    weights = {}
    hits = {}
    codes = np.arange(65536)
    rank = np.maximum.reduce([(codes // 16**j) % 16 for j in range(4)])
    for m in models:
        w = np.frombuffer(unbinary(read(m["path"])["weights"]), np.float32).reshape(17, 65536)
        assert sha(w.tobytes()) == m["model_sha256"]
        weights[m["id"]] = w
        cp = read(m["checkpoint_path"])
        h = unpack(cp["address_hits"], np.uint32, (17, 65536))
        hits[m["id"]] = h
        changed = (
            unpack(cp["numerically_changed"], np.uint8, (17, 65536))
            if "numerically_changed" in cp
            else None
        )
        coverage[m["id"]] = {
            "model": m,
            "references": int(h.sum()),
            "visited": int((h > 0).sum()),
            "unvisited_fraction": float((h == 0).mean()),
            "per_pattern_visited": (h > 0).sum(axis=1).tolist(),
            "updated_unique": int((h > 0).sum()),
            "numeric_change_mask_count": int(changed.sum()) if changed is not None else None,
            "change_scope": "3500 onward"
            if "phase731" in m["id"]
            else "3000 onward"
            if m.get("arm") in ("A", "B")
            else "see source checkpoint",
            "weight_quantiles": np.quantile(w, [0, 0.01, 0.5, 0.99, 1]).tolist(),
            "per_pattern_weight_max_abs": np.abs(w).max(axis=1).tolist(),
            "per_pattern_weight_l2": np.linalg.norm(w, axis=1).tolist(),
            "rank_coverage": {
                str(1 << r): {
                    "available": int((rank == r).sum() * 17),
                    "visited": int((h[:, rank == r] > 0).sum()),
                    "references": int(h[:, rank == r].sum()),
                    "changed": int(changed[:, rank == r].sum()) if changed is not None else None,
                }
                for r in (9, 10, 11, 12, 13, 14, 15)
            },
        }
    delta = {}
    for b in range(3):
        cohort = sorted(
            [m for m in reg["models"] if m["lineage"] == b], key=lambda m: m["training_games"]
        )
        h0, h1 = hits[cohort[0]["id"]], hits[cohort[-1]["id"]]
        d = h1.astype(np.int64) - h0
        assert (d >= 0).all()
        delta[str(b)] = {
            "new_unique": int(((h0 == 0) & (h1 > 0)).sum()),
            "additional_references": int(d.sum()),
            "references_to_previously_known": int(d[h0 > 0].sum()),
            "top_1percent_address_reference_share": float(
                np.sort(d.ravel())[-11141:].sum() / d.sum()
            ),
            "weight_delta_l2": float(
                np.linalg.norm(weights[cohort[-1]["id"]] - weights[cohort[0]["id"]])
            ),
        }
    rng = np.random.default_rng(reg["sampling_seed"])
    samples = {}
    counts = {}
    distributions = {}
    for role, folders in [
        ("training", sorted(Path("runs/phase731/study").glob("*/games"))),
        ("evaluation", sorted(Path("runs/phase731/evaluation").glob("*"))),
    ]:
        for folder in folders:
            if not folder.is_dir():
                continue
            total = np.zeros((6, 39), np.int64)
            histogram = np.zeros(6, np.int64)
            games = 0
            steps = 0
            survivals = {str(t): [] for t in (1024, 2048, 4096)}
            for ref, row in Store(folder).iter_records():
                if research_seconds() > 1500 or phase_seconds() > 6400:
                    raise RuntimeError("safe analysis stop")
                g = row["game"]
                pre, after, scores, *_ = replay(g, 12000)
                f, _ = features(after)
                bucket = np.minimum(5, np.maximum(0, after.max(axis=1) - 8))
                histogram += np.bincount(bucket, minlength=6)
                games += 1
                steps += len(after)
                for k in range(6):
                    select = np.flatnonzero(bucket == k)
                    if len(select):
                        total[k] += f[select].sum(axis=0)
                    key = f"{role}-{k}"
                    samples.setdefault(key, [])
                    counts.setdefault(key, 0)
                    for i in select:
                        counts[key] += 1
                        j = int(rng.integers(counts[key]))
                        if len(samples[key]) < 4:
                            j = len(samples[key])
                        if j < 4:
                            s = {
                                "source": folder.as_posix(),
                                "slot": ref["index"],
                                "seed": g["seed"],
                                "step": int(i),
                                "board": pre[i].tolist(),
                                "after": after[i].tolist(),
                                "realized_future_score": int(scores[-1] - scores[i + 1]),
                                "stratum": key,
                            }
                            if j == len(samples[key]):
                                samples[key].append(s)
                            else:
                                samples[key][j] = s
                for t in (1024, 2048, 4096):
                    arrival = np.flatnonzero(pre.max(axis=1) >= t.bit_length() - 1)
                    if len(arrival):
                        survivals[str(t)].append(int(len(after) - arrival[0]))
            distributions[folder.as_posix()] = {
                "role": role,
                "games": games,
                "steps": steps,
                "stratum_feature_sums": total.tolist(),
                "stratum_counts": histogram.tolist(),
                "feature_columns": "maxrank,bucket,empty,legal,corner,16 positions,18 rank counts; sums not means",
                "survival": {
                    k: {"count": len(v), "mean": float(np.mean(v)) if v else None}
                    for k, v in survivals.items()
                },
            }
            print(folder, games, steps, flush=True)
    fixed = [s for v in samples.values() for s in v]
    write_json(ROOT / "fixed-samples.json", {"population_counts": counts, "samples": fixed})
    comparisons = []
    for s in fixed:
        board = np.array(s["board"], np.int8)
        after = np.array(s["after"], np.int8)
        ch = candidates(board)
        spawned, _, _ = spawn_tree(ch[0], ch[2])
        leaf, _, legal = next_choices(spawned)
        leafids = indices(leaf[legal])
        for m in models:
            w = weights[m["id"]]
            h = hits[m["id"]]
            ids = indices(after[None])[0]
            one = search(ch, w, True, 1)[0]
            two = search(ch, w, True, 2)[0]
            orders = [
                np.flatnonzero(ch[2])[np.argsort(-q[ch[2]], kind="stable")].tolist()
                for q in (one, two)
            ]
            comparisons.append(
                {
                    "sample": fixed.index(s),
                    "model": m["id"],
                    "V": float(tuple_predict(after[None], w)[0]),
                    "future_realized_scaled": s["realized_future_score"] / 1024,
                    "immediate_rewards": ch[1].tolist(),
                    "Q1": [float(x) if np.isfinite(x) else None for x in one],
                    "Q2": [float(x) if np.isfinite(x) else None for x in two],
                    "orders": orders,
                    "gaps": [
                        float(q[o[0]] - q[o[1]]) if len(o) > 1 else None
                        for q, o in zip((one, two), orders, strict=True)
                    ],
                    "unvisited_fraction": float((h[np.arange(17), ids] == 0).mean()),
                    "virtual_leaf_unvisited_fraction": float(
                        (h[np.arange(17)[None, :], leafids] == 0).mean()
                    )
                    if len(leafids)
                    else None,
                }
            )
    write_json(
        ROOT / "diagnosis.json",
        {
            "coverage": coverage,
            "growth3000_5000": delta,
            "distributions": distributions,
            "fixed_board_comparisons": comparisons,
            "samples": len(fixed),
            "new_games": 0,
            "cpu_seconds": time.process_time() - cpu,
            "seconds": time.perf_counter() - wall,
            "patterns": PATTERNS.tolist(),
            "encoding": "4 cells, base16, min(rank,15); distinct ranks10/11/12, clipping at32768 and above; local features alias outside-pattern context",
            "A_stability": read("artifacts/phase731/stability-summary.json"),
            "AB_reference": read("artifacts/phase730/training-diagnosis.json"),
            "previous_evaluation_coverage": {
                n: r["coverage"]
                for n, r in read("artifacts/phase731/evaluation-results.json")["conditions"].items()
            },
            "training_high_experience": read("artifacts/phase731/results.json")["training"],
        },
    )


if __name__ == "__main__":
    {"register": register, "diagnose": diagnose}[sys.argv[1]]()
