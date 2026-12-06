"""Exploratory frozen-record diagnostics; never starts a game or updates weights."""

import hashlib
import sys
import time
import zlib
from collections import Counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numba import njit

from learning_2048.afterstate import local_fast as fast
from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.local_value import PATTERNS, unpack
from learning_2048.afterstate.search import next_choices, spawn_tree
from learning_2048.afterstate.training import Replay
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from learning_2048_phase61.kernel import addresses
from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase610.expectimax_fast import action_values2, value_no_indices
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase712_replay import features, replay
from scripts.phase720_config import read, specs
from scripts.phase721_study import verify
from scripts.phase722_guard import ROOT, phase_seconds, research_seconds

SEED = 72220261207
LIMIT = 256


def register():
    handoff = verify()
    write_json(
        ROOT / "registration.json",
        {
            "exploratory": True,
            "new_training_games": 0,
            "new_evaluation_games": 0,
            "models": handoff["all_twelve_models"],
            "controls": handoff["fixed_first_generation_models"],
            "records": "all 9000 phase720 training and all 2800 phase721 evaluation games",
            "sampling_seed": SEED,
            "sample_limit": LIMIT,
            "sampling": (
                "four saved positions floor((moves-1)*[0,.333,.667,1]); min SHA256 "
                "priority per "
                "source/model/1000-game-block/max-rank/empty-bin/legal-count; "
                "round-robin sorted rank strata to 256"
            ),
            "primary_metrics": [
                "visits",
                "pattern coverage",
                "actual replay minibatches",
                "saved TD diagnostics",
                "realized-continuation errors",
                "same-board action ranks",
                "feature saturation and distances",
                "same-board timings",
            ],
            "statistics": (
                "descriptive per lineage and game; strata unweighted, not population "
                "estimates; no causal or optimal-policy claim"
            ),
            "research_forecast_seconds": 1500,
            "phase_forecast_seconds": 6500,
            "rss_forecast_bytes": 850000000,
            "artifact_forecast_bytes": 200000000,
            "timing": (
                "one cold warmup per frozen function then three repeats of saved-board "
                "one/two-step calls; wall perf_counter_ns"
            ),
            "seed_ledger": {
                "seeds": handoff["evaluation_seeds"],
                "status": (
                    "consumed for exploratory diagnosis; never unused confirmatory seeds again"
                ),
            },
        },
    )


def guard():
    if research_seconds() > 1700 or phase_seconds() > 6500:
        raise RuntimeError("Diagnostic safe cutoff")


@njit(cache=True)
def counts(boards, hist, patterns):
    for b in boards:
        hist[0, b.max()] += 1
        hist[1, np.sum(b == 0)] += 1
        for rank in b:
            hist[2, rank] += 1
        for p in range(17):
            code = 0
            for cell in PATTERNS[p]:
                code = code * 18 + min(17, b[cell])
            patterns[p, code] += 1


def summary(hist, pattern):
    codes = np.arange(18**4)
    high = np.any(np.array([(codes // 18**i) % 18 >= 10 for i in range(4)]), axis=0)
    return {
        "max_rank": hist[0].tolist(),
        "empty_count": hist[1].tolist(),
        "tile_counts": hist[2].tolist(),
        "pattern_unique": np.count_nonzero(pattern, axis=1).tolist(),
        "pattern_coverage_denominator": 18**4,
        "pattern_visits": pattern.sum(axis=1).tolist(),
        "high_rank_ge10_pattern_unique": np.count_nonzero(pattern[:, high], axis=1).tolist(),
        "high_pattern_denominator": int(high.sum()),
        "top_pattern_counts": [
            [[int(k), int(row[k])] for k in np.argsort(row)[-5:][::-1]] for row in pattern
        ],
    }


def stream():
    assert read(ROOT / "budget-gate.json")["passed"]
    registration = read(ROOT / "registration.json")
    pools, groups, td, buffers, batches = {}, {}, {}, {}, {}

    def consume(game, source, model, block):
        pre, after, scores, _, _ = replay(game, 12000)
        key = f"{source}/{model}/{block}"
        if key not in groups:
            groups[key] = {
                "hist": np.zeros((3, 18), np.int64),
                "patterns": np.zeros((17, 18**4), np.uint32),
                "legal": np.zeros(5, np.int64),
                "games": Counter(),
            }
        g = groups[key]
        counts(after, g["hist"], g["patterns"])
        g["legal"] += np.bincount(features(after)[0][:, 3], minlength=5)
        g["games"][str(game["max_tile"])] += 1
        for step in sorted(set(np.linspace(0, len(after) - 1, 4).astype(int))):
            b = pre[step]
            legal = int(candidates(b)[2].sum())
            empty = int((b == 0).sum())
            bucket = (source, model, block, int(b.max()), min(2, empty // 3), legal)
            identity = f"{SEED}/{key}/{game['seed']}/{step}"
            priority = hashlib.sha256(identity.encode()).hexdigest()
            row = {
                "source": source,
                "model": model,
                "block": block,
                "seed": game["seed"],
                "step": int(step),
                "board": b.tolist(),
                "after": after[step].tolist(),
                "post": pre[step + 1].tolist(),
                "remaining_score": int(scores[-1] - scores[step + 1]),
                "final_score": game["score"],
                "final_max_tile": game["max_tile"],
                "max_rank": int(b.max()),
                "empties": empty,
                "legal_count": legal,
                "priority": priority,
            }
            if bucket not in pools or priority < pools[bucket]["priority"]:
                pools[bucket] = row
        return pre, after

    plan = read("configs/phase720-plan.json")
    for spec in specs(plan):
        name = spec["id"]
        ring = Replay(plan["capacity"])
        rng = np.random.default_rng(spec["sampling_seed"])
        steps = total = 0
        bh = np.zeros((3, 18), np.int64)
        bp = np.zeros((17, 18**4), np.uint32)
        updates = []
        for _, cp in Store(f"runs/phase720/study/{name}/checkpoints").iter_records():
            for item in cp["games"]:
                game = item["game"]
                pre, after = consume(game, "training", name, total // 1000 + 1)
                for a, post in zip(after, pre[1:], strict=True):
                    ring.append(a, post)
                    steps += 1
                    if steps % plan["update_every"] == 0 and ring.size >= plan["warmup"]:
                        sample = ring.sample(rng, plan["batch"])
                        counts(sample[:, 0], bh, bp)
                total += 1
            assert rng.bit_generator.state == cp["learner"]["sampling_rng"]
            saved = np.frombuffer(
                zlib.decompress(unbinary(cp["learner"]["replay"]["boards"])), np.int8
            ).reshape(-1, 2, 16)
            assert np.array_equal(saved, ring.data[: ring.size])
            updates.extend(
                {**r, "game_block": (cp["complete_games"] - 1) // 1000 + 1} for r in cp["updates"]
            )
            guard()
        assert total == 3000
        h = np.zeros((3, 18), np.int64)
        p = np.zeros((17, 18**4), np.uint32)
        counts(ring.data[: ring.size, 0], h, p)
        buffers[name] = summary(h, p)
        batches[name] = {**summary(bh, bp), "reconstructed_sampling_rng_and_buffer_exact": True}
        td[name] = [
            {
                "block": i + 1,
                "updates": len(rows),
                **{
                    k: {
                        "mean": float(np.mean([r[k] for r in rows])),
                        "max": float(np.max([r[k] for r in rows])),
                    }
                    for k in ("loss", "td_abs", "gradient_l2")
                },
                "predicted": np.mean([r["value"] for r in rows], axis=0).tolist(),
                "target": np.mean([r["target"] for r in rows], axis=0).tolist(),
            }
            for i in range(3)
            if (rows := [r for r in updates if r["game_block"] == i + 1])
        ]
        print(
            f"{name}: 3000 games, {steps} steps, {len(updates)} updates; "
            "exact minibatch reconstruction",
            flush=True,
        )
        del ring, bp, p
    for folder in sorted(__import__("pathlib").Path("runs/phase721/evaluation").iterdir()):
        if not folder.is_dir():
            continue
        for _, row in Store(folder).iter_records():
            consume(row["game"], "evaluation", folder.name, 0)
        print(f"{folder.name}: 200 archived evaluations", flush=True)
        guard()
    strata = {}
    for r in pools.values():
        strata.setdefault(r["max_rank"], []).append(r)
    for rows in strata.values():
        rows.sort(key=lambda r: r["priority"])
    selected = []
    while len(selected) < registration["sample_limit"] and any(strata.values()):
        for rank in sorted(strata):
            if strata[rank] and len(selected) < LIMIT:
                selected.append(strata[rank].pop(0))
    write_json(ROOT / "samples.json", {"boards": selected, "pool_size": len(pools)})
    output = {
        k: {
            **summary(v["hist"], v["patterns"]),
            "legal_counts": v["legal"].tolist(),
            "game_max_tiles": dict(v["games"]),
        }
        for k, v in groups.items()
    }
    unions = {
        c: sum(groups[f"training/phase720-local-{c}/{b}"]["patterns"] for b in (1, 2, 3))
        for c in "abc"
    }
    for key, group in groups.items():
        if not key.startswith("evaluation/"):
            continue
        name = key.split("/")[1]
        train = (
            unions[name.split("-")[2]]
            if name.startswith("phase720-local")
            else sum(unions.values())
        )
        p = group["patterns"]
        output[key]["unseen_pattern_visit_fraction_by_window"] = (
            np.sum(p * (train == 0), axis=1) / p.sum(axis=1)
        ).tolist()
        codes = np.arange(18**4)
        high = np.any(np.array([(codes // 18**i) % 18 >= 10 for i in range(4)]), axis=0)
        den = p[:, high].sum(axis=1)
        numerator = np.sum(p[:, high] * (train[:, high] == 0), axis=1)
        output[key]["high_pattern_visit_denominators"] = den.tolist()
        output[key]["unseen_high_pattern_visit_fraction_by_window"] = np.divide(
            numerator, den, out=np.zeros(17, dtype=float), where=den > 0
        ).tolist()
    write_json(
        ROOT / "experience.json",
        {
            "groups": output,
            "final_buffers": buffers,
            "actual_minibatches": batches,
            "saved_td": td,
            "training_games": 9000,
            "evaluation_games": 2800,
        },
    )


def stat(x):
    x = np.asarray(x, dtype=float)
    return {
        "mean": float(x.mean()),
        "p95": float(np.percentile(x, 95)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def ranks(x):
    _, inverse, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n + 1) / 2)[inverse]


def compare():
    handoff = verify()
    sample = read(ROOT / "samples.json")["boards"]
    boards = np.array([r["board"] for r in sample], np.int8)
    fast.pattern_ids(boards[:1])
    addresses(boards[0])
    after = np.array([r["after"] for r in sample], np.int8)
    realized = np.array([r["remaining_score"] / 1024 for r in sample])
    models, predictions, choices = {}, {}, {}
    rows = []
    for model in [*handoff["all_twelve_models"], *handoff["fixed_first_generation_models"]]:
        local = "model_sha256" in model
        name = model.get("id", model["path"])
        if local:
            params = unpack(unbinary(read(model["path"])["weights"]))
            pred = fast.predict(after, params).astype(float)
            hidden = np.tanh(fast.first_layer(after, params[0], params[1]))
            flat = hidden.reshape(-1, 16)
            corr = np.nan_to_num(np.corrcoef(flat.T))
            distances = np.linalg.norm(flat[1:] - flat[:-1], axis=1)
            changed = after.copy()
            changed[:, 0] = np.minimum(changed[:, 0] + 1, 17)
            sensitivity = fast.predict(changed, params) - pred
            models[name] = {
                "feature_output": stat(flat),
                "saturation_abs_gt_099": float(np.mean(np.abs(flat) > 0.99)),
                "feature_abs_correlation_mean": float(
                    np.mean(np.abs(corr[np.triu_indices(16, 1)]))
                ),
                "adjacent_feature_distances": stat(distances),
                "single_tile_synthetic_value_delta": stat(sensitivity),
                "weight_l2": float(np.linalg.norm(np.concatenate([a.ravel() for a in params]))),
                "error": {
                    "bias": float(np.mean(pred - realized)),
                    "mae": float(np.mean(abs(pred - realized))),
                    "rmse": float(np.sqrt(np.mean((pred - realized) ** 2))),
                },
                "negative_values": int(np.sum(pred < 0)),
                "finite": bool(np.isfinite(pred).all()),
                "error_by_rank": {
                    str(k): stat((pred - realized)[boards.max(axis=1) == k])
                    for k in np.unique(boards.max(axis=1))
                },
            }
            model_stage = int(name.rsplit("-", 1)[1])
            target_params = params
            if model_stage:
                lineage = name.split("-games-")[0]
                checkpoint = pair(
                    __import__("pathlib").Path(f"runs/phase720/study/{lineage}/checkpoints"),
                    model_stage // 25 - 1,
                    0,
                )
                target_params = unpack(unbinary(checkpoint["learner"]["target"]))
            post = np.array([r["post"] for r in sample], np.int8)
            leaves, gains, mask = next_choices(post)
            q = np.full(mask.shape, -np.inf)
            q[mask] = gains[mask] / 1024 + fast.predict(leaves[mask], target_params)
            target = np.where(mask.any(axis=1), q.max(axis=1), 0)
            error = pred - target
            huber = np.where(abs(error) <= 1, error**2 / 2, abs(error) - 0.5)
            models[name]["frozen_sample_td"] = {
                "absolute_error": stat(abs(error)),
                "huber_loss": stat(huber),
                "by_rank": {
                    str(k): stat(abs(error)[boards.max(axis=1) == k])
                    for k in np.unique(boards.max(axis=1))
                },
            }
            models[name]["continuation_spearman"] = float(
                np.corrcoef(ranks(pred), ranks(realized))[0, 1]
            )
            models[name]["error_by_origin"] = {
                origin: {
                    "boards": len(ids),
                    "bias": float(np.mean((pred - realized)[ids])),
                    "mae": float(np.mean(abs(pred - realized)[ids])),
                }
                for origin in ("training", "local-evaluation", "legacy-evaluation")
                if (
                    ids := [
                        i
                        for i, r in enumerate(sample)
                        if (
                            "training"
                            if r["source"] == "training"
                            else "legacy-evaluation"
                            if r["model"].startswith("legacy")
                            else "local-evaluation"
                        )
                        == origin
                    ]
                )
            }
            initial_model = next(
                m for m in handoff["all_twelve_models"] if m["id"] == name.rsplit("-", 1)[0] + "-0"
            )
            initial = np.frombuffer(unbinary(read(initial_model["path"])["weights"]), np.float32)
            current = np.concatenate([a.ravel() for a in params])
            models[name]["weight_change_from_initial_l2"] = float(np.linalg.norm(current - initial))
            embedding_change = params[0].reshape(4, 18, 16) - initial[:1152].reshape(4, 18, 16)
            models[name]["first_layer_change_by_rank_l2"] = np.sqrt(
                np.sum(embedding_change.astype(float) ** 2, axis=(0, 2))
            ).tolist()
            for i in range(len(flat) - 1):
                if distances[i] < 0.1 and not np.array_equal(
                    after[i // 17, PATTERNS[i % 17]], after[(i + 1) // 17, PATTERNS[(i + 1) % 17]]
                ):
                    rows.append(
                        {
                            "model": name,
                            "feature_indices": [i, i + 1],
                            "distance": float(distances[i]),
                            "patterns": [
                                after[i // 17, PATTERNS[i % 17]].tolist(),
                                after[(i + 1) // 17, PATTERNS[(i + 1) % 17]].tolist(),
                            ],
                        }
                    )
        else:
            params, info = load_checkpoint(model["path"])
            pred = np.array([value_no_indices(params, b) for b in after])
            models[name] = {
                "checkpoint_metadata": info,
                "parameters": int(params.size),
                "bytes": int(params.nbytes),
                "nonzero_parameters": int(np.count_nonzero(params)),
                "value": stat(pred),
            }
        predictions[name] = pred.tolist()
        qrows, timings = (
            [],
            {k: [] for k in ("encode", "value", "branches", "leaf", "aggregate", "one", "two")},
        )
        for i, b in enumerate(boards):
            ch = candidates(b)
            if local:
                fast.search(ch, params, 2)
            else:
                action_values2(params, b, 0, bool(b.max() >= 11))
            q1 = q2 = None
            for _repeat in range(3):
                t = time.perf_counter_ns()
                fast.pattern_ids(b[None]) if local else addresses(b)
                timings["encode"].append(time.perf_counter_ns() - t)
                t = time.perf_counter_ns()
                fast.predict(ch[0][ch[2]], params) if local else [
                    value_no_indices(params, a) for a in ch[0][ch[2]]
                ]
                timings["value"].append(time.perf_counter_ns() - t)
                t = time.perf_counter_ns()
                if local:
                    spawned, roots, probs = spawn_tree(ch[0], ch[2])
                    leaves, gains, mask = next_choices(spawned)
                else:
                    spawned, roots, probs = spawn_tree(ch[0], ch[2])
                    leaves, gains, mask = next_choices(spawned)
                timings["branches"].append(time.perf_counter_ns() - t)
                t = time.perf_counter_ns()
                vals = (
                    fast.predict(leaves[mask], params)
                    if local
                    else np.array([value_no_indices(params, a) for a in leaves[mask]])
                )
                timings["leaf"].append(time.perf_counter_ns() - t)
                t = time.perf_counter_ns()
                v = np.full(mask.shape, -np.inf)
                v[mask] = vals + gains[mask] / (1024 if local else 1)
                np.bincount(
                    roots, weights=probs * np.where(mask.any(axis=1), v.max(axis=1), 0), minlength=4
                )
                timings["aggregate"].append(time.perf_counter_ns() - t)
                t = time.perf_counter_ns()
                if local:
                    q1 = fast.search(ch, params, 1)[0]
                else:
                    q1 = np.full(4, -np.inf)
                    for a in np.flatnonzero(ch[2]):
                        q1[a] = (
                            ch[1][a]
                            + (4096 if b.max() < 11 and ch[0][a].max() >= 11 else 0)
                            + value_no_indices(params, ch[0][a])
                        )
                timings["one"].append(time.perf_counter_ns() - t)
                t = time.perf_counter_ns()
                q2 = (
                    fast.search(ch, params, 2)[0]
                    if local
                    else action_values2(params, b, 0, bool(b.max() >= 11))[0]
                )
                timings["two"].append(time.perf_counter_ns() - t)
            legal = np.flatnonzero(ch[2])
            order1 = legal[np.argsort(-q1[legal], kind="stable")].tolist()
            order2 = legal[np.argsort(-q2[legal], kind="stable")].tolist()
            qrows.append(
                {
                    "sample": i,
                    "reward": ch[1][legal].tolist(),
                    "legal": legal.tolist(),
                    "one": q1[legal].tolist(),
                    "two": q2[legal].tolist(),
                    "rank_one": order1,
                    "rank_two": order2,
                    "best_gap": float(q2[order2[0]] - q2[order2[1]]) if len(legal) > 1 else None,
                }
            )
        choices[name] = qrows
        models[name]["timing_ns"] = {k: stat(v) for k, v in timings.items()}
        models[name]["one_two_disagreement"] = float(
            np.mean([r["rank_one"][0] != r["rank_two"][0] for r in qrows])
        )
        print(f"{name}: same-board model diagnostics done", flush=True)
        guard()
    write_json(
        ROOT / "comparison.json",
        {
            "models": models,
            "predictions": predictions,
            "actions": choices,
            "near_feature_examples": rows[:100],
            "near_feature_pair_count": len(rows),
            "pair_population": "adjacent sample-pattern rows only; not all pairs",
            "component_timing_caution": (
                "branch/leaf/aggregation measured via common materialized diagnostic "
                "pipeline; legacy native fused two-step timed separately, components "
                "not additive"
            ),
        },
    )
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for c in "abc":
        ids = [f"phase720-local-{c}-games-{n}" for n in (0, 1000, 2000, 3000)]
        ax.plot(
            (0, 1000, 2000, 3000),
            [models[n]["error"]["mae"] for n in ids],
            marker="o",
            label=c.upper(),
        )
    ax.set(
        xlabel="Training games",
        ylabel="Continuation MAE (score / 1024)",
        title="Fixed stratified saved boards; exploratory, policy-dependent targets",
    )
    ax.legend()
    fig.savefig(ROOT / "value-errors.png", dpi=150)


if __name__ == "__main__":
    {"register": register, "stream": stream, "compare": compare}[sys.argv[1]]()
