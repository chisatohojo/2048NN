"""Frozen action and value diagnostics on recorded positions."""

import math
from collections import defaultdict
from itertools import combinations

import numpy as np

from learning_2048.afterstate.search import choose, greedy, two_move
from learning_2048.afterstate.value import predict
from learning_2048_phase6.kernel import candidates
from learning_2048_phase610.expectimax_fast import action_values2
from scripts.phase712_replay import SCALE, keyed


def rankdata(values):
    values = np.asarray(values)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    del unique
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def spearman(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def tau_b(a, b):
    pairs = list(combinations(range(len(a)), 2))
    left = [int(np.sign(a[i] - a[j])) for i, j in pairs]
    right = [int(np.sign(b[i] - b[j])) for i, j in pairs]
    denominator = math.sqrt(sum(x != 0 for x in left) * sum(y != 0 for y in right))
    return (
        sum(x * y for x, y in zip(left, right, strict=True)) / denominator if denominator else None
    )


def gap(q):
    first, second = sorted(q, reverse=True)[:2]
    return float(first - second)


def describe(values):
    if not len(values):
        return None
    return {
        "mean": float(np.mean(values)),
        "quantiles_min_p05_median_p95_max": np.quantile(values, [0, 0.05, 0.5, 0.95, 1]).tolist(),
    }


def numeric(values):
    return np.asarray([x for x in values if x is not None], dtype=np.float64)


def cluster_interval(keys, values, plan, label):
    groups = defaultdict(list)
    for key, value in zip(keys, values, strict=True):
        groups[key].append(value)
    means = np.array([np.mean(row) for _, row in sorted(groups.items())])
    if len(means) < 2:
        return {"games": len(means), "mean": float(means[0]) if len(means) else None, "ci95": None}
    rng = np.random.default_rng(keyed(plan["bootstrap_seed"], label))
    boot = means[rng.integers(len(means), size=(plan["bootstrap_draws"], len(means)))].mean(axis=1)
    return {
        "games": len(means),
        "mean": float(means.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def direction_record(position, weights, target, choices):
    after, rewards, mask = choices
    q1 = greedy(choices, weights)
    q2, nodes, leaves = two_move(choices, weights)
    a, b = choose(q1, mask), choose(q2, mask)
    q1, q2 = q1[mask], q2[mask]
    reward = rewards[mask] / SCALE
    value = q1 - reward
    follow = q2 - reward
    index = int(np.count_nonzero(mask[: position.action]))
    if not np.array_equal(after[position.action], position.after):
        raise ValueError("Chosen afterstate differs from tape")
    if position.spawned_legal:
        target_choice = candidates(position.spawned)
        target_q = greedy(target_choice, target)
        winner = choose(target_q, target_choice[2])
        td = float(target_q[winner])
        td_reward = int(target_choice[1][winner])
    else:
        td = 0.0
        td_reward = 0
    return {
        "q1": q1.tolist(),
        "q2": q2.tolist(),
        "v": value.tolist(),
        "best1": a,
        "best2": b,
        "gap1": gap(q1) if len(q1) > 1 else None,
        "gap2": gap(q2) if len(q2) > 1 else None,
        "tau": tau_b(q1, q2),
        "recorded_v": float(value[index]),
        "td_proxy": td,
        "td_proxy_immediate_reward": td_reward,
        "best1_negative_value": bool(value[np.argmax(q1)] < 0),
        "best2_negative_continuation": bool(follow[np.argmax(q2)] < 0),
        "q1_rank": rankdata(-q1).tolist(),
        "q2_rank": rankdata(-q2).tolist(),
        "nodes2": nodes,
        "leaves2": leaves,
    }


def sample_records(group, sample, online, targets, legacy):
    for bucket, heap in enumerate(sample.heaps):
        for _, slot, seed, positions in sorted(heap, key=lambda entry: entry[1]):
            for p in positions:
                choices = candidates(p.board)
                mask = choices[2]
                if mask.sum() != p.legal or not mask[p.action]:
                    raise ValueError("Legal mask differs")
                actions = np.flatnonzero(mask)
                row = {
                    "group": group,
                    "slot": slot,
                    "seed": seed,
                    "step_before_action": p.step,
                    "pre_tile_bucket": bucket,
                    "after_tile_bucket": p.after_bucket,
                    "pre_board_ranks": p.board.tolist(),
                    "after_board_ranks": p.after.tolist(),
                    "post_board_ranks": p.spawned.tolist(),
                    "pre_empty": p.empty,
                    "legal": actions.tolist(),
                    "recorded_action": p.action,
                    "remaining": p.remaining,
                    "natural": p.natural,
                    "future": p.future,
                    "rewards": choices[1][mask].tolist(),
                    "post_legal_n": p.spawned_legal,
                    "models": {
                        str(n): direction_record(p, online[n], targets[n], choices)
                        for n in (1000, 5000)
                    },
                }
                if group.endswith("-5000-2"):
                    predictions = {
                        str(n): float(predict(p.after[None], online[n])[0])
                        for n in (2000, 3000, 4000)
                    }
                    row["intermediate_afterstate_v"] = predictions
                if legacy is not None:
                    q, legacy_mask, _ = action_values2(legacy, p.board, 0, p.board.max() >= 11)
                    if not np.array_equal(mask, legacy_mask):
                        raise ValueError("Legacy legal mask differs")
                    q = q[mask]
                    row["legacy0_q_score_units"] = q.tolist()
                    row["legacy0_best_set"] = actions[q == q.max()].tolist()
                yield row


def action_summary(rows, milestone):
    key = str(milestone)
    records = [row["models"][key] for row in rows]
    disagreements = [r["best1"] != r["best2"] for r in records]
    taus = numeric(r["tau"] for r in records)
    chosen_rewards = np.array(
        [
            [row["rewards"][row["legal"].index(r[f"best{i}"])] / SCALE for i in (1, 2)]
            for row, r in zip(rows, records, strict=True)
        ]
    )
    q_changes = np.array(
        [
            r["q2"][row["legal"].index(r["best2"])] - r["q2"][row["legal"].index(r["best1"])]
            for row, r in zip(rows, records, strict=True)
        ]
    )
    immediate_changes = chosen_rewards[:, 1] - chosen_rewards[:, 0]
    return {
        "boards": len(rows),
        "games": len({r["seed"] for r in rows}),
        "single_legal": sum(len(r["legal"]) == 1 for r in rows),
        "disagree_count": int(sum(disagreements)),
        "mean_tau_b": float(taus.mean()) if len(taus) else None,
        "tau_b_denominator": len(taus),
        "best_next_gap1": describe(numeric(r["gap1"] for r in records)),
        "best_next_gap2": describe(numeric(r["gap2"] for r in records)),
        "mean_selected_immediate_reward_depth1_depth2": chosen_rewards.mean(axis=0).tolist(),
        "mean_q2_delta_including_no_switch": float(q_changes.mean()),
        "mean_q2_immediate_delta_including_no_switch": float(immediate_changes.mean()),
        "mean_q2_continuation_delta_including_no_switch": float(
            (q_changes - immediate_changes).mean()
        ),
        "depth1_winner_with_negative_v": sum(r["best1_negative_value"] for r in records),
        "depth2_winner_with_negative_continuation": sum(
            r["best2_negative_continuation"] for r in records
        ),
        "depth1_winner_negative_v_and_disagree": sum(
            r["best1_negative_value"] and d for r, d in zip(records, disagreements, strict=True)
        ),
    }


def value_summary(rows, milestone):
    key = str(milestone)
    records = [row["models"][key] for row in rows]
    predictions = np.array([r["recorded_v"] for r in records])
    future = np.array([r["future"] for r in rows])
    residual = predictions - future
    negative = predictions < 0
    td = np.array([r["td_proxy"] for r in records])
    legal_values = np.array([v for r in records for v in r["v"]])
    return {
        "boards": len(rows),
        "games": len({r["seed"] for r in rows}),
        "prediction": describe(predictions),
        "actual_future": describe(future),
        "mean_error": float(residual.mean()),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "spearman": spearman(predictions, future),
        "over": int(np.count_nonzero(residual > 0)),
        "under": int(np.count_nonzero(residual < 0)),
        "neg_selected_n": int(negative.sum()),
        "negative_selected": describe(predictions[negative]),
        "legal_values_n": len(legal_values),
        "legal_values_negative_n": int(np.count_nonzero(legal_values < 0)),
        "td_proxy_terminal_n": sum(r["post_legal_n"] == 0 for r in rows),
        "td_proxy": describe(td),
        "td_proxy_negative_n": int(np.count_nonzero(td < 0)),
        "td_proxy_negative_with_positive_immediate_reward_n": sum(
            r["td_proxy"] < 0 and r["td_proxy_immediate_reward"] > 0 for r in records
        ),
        "negative_td_proxy": describe(td[td < 0]),
    }


def by(rows, fn):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(fn(row))].append(row)
    return grouped


def summaries(rows, plan, group):
    action, value, training_changes = {}, {}, {}
    natural = [r for r in rows if r["natural"]]
    buckets = by(rows, lambda row: row["pre_tile_bucket"])

    def near(row):
        return "near" if row["remaining"] <= plan["end_near_steps"] else "other"

    for n in (1000, 5000):
        key = str(n)
        action[key] = {
            "all": action_summary(rows, n),
            "by_pre_tile": {tag: action_summary(data, n) for tag, data in buckets.items()},
            "by_empty": {
                tag: action_summary(data, n)
                for tag, data in by(rows, lambda r: r["pre_empty"]).items()
            },
            "by_legal": {
                tag: action_summary(data, n)
                for tag, data in by(rows, lambda r: len(r["legal"])).items()
            },
            "tile_game_intervals": {
                tag: cluster_interval(
                    [r["seed"] for r in data],
                    [r["models"][key]["best1"] != r["models"][key]["best2"] for r in data],
                    plan,
                    f"{group}:{n}:{tag}:action",
                )
                for tag, data in {"all": rows, **buckets}.items()
            },
        }
        value[key] = {
            "all": value_summary(natural, n) if natural else None,
            "by_after_tile": {
                tag: value_summary(data, n)
                for tag, data in by(natural, lambda r: r["after_tile_bucket"]).items()
            },
            "by_end_distance": {
                tag: value_summary(data, n) for tag, data in by(natural, near).items()
            },
            "by_tile_and_end_distance": {
                tag: value_summary(data, n)
                for tag, data in by(
                    natural, lambda r: f"{r['after_tile_bucket']}:{near(r)}"
                ).items()
            },
            "capped_samples": len(rows) - len(natural),
        }
    for depth in (1, 2):
        name = f"best{depth}"
        training_changes[name] = {
            tag: {
                "changed": sum(
                    r["models"]["1000"][name] != r["models"]["5000"][name] for r in data
                ),
                "boards": len(data),
            }
            for tag, data in {"all": rows, **buckets}.items()
        }
    for tag, data in {"all": natural, **by(natural, lambda r: r["after_tile_bucket"])}.items():
        differences = [
            abs(r["models"]["5000"]["recorded_v"] - r["future"])
            - abs(r["models"]["1000"]["recorded_v"] - r["future"])
            for r in data
        ]
        training_changes[f"mae5000_minus_1000:{tag}"] = cluster_interval(
            [r["seed"] for r in data], differences, plan, f"{group}:{tag}:mae"
        )
    return {"action": action, "value": value, "checkpoint_change": training_changes}


def reference_summary(rows, milestone):
    def summarize(group):
        matches, tau, rewards = [], [], []
        for row in group:
            fit = row["models"][str(milestone)]
            best = row["legacy0_best_set"]
            matches.append(fit["best2"] in best)
            tau.append(tau_b(fit["q2"], row["legacy0_q_score_units"]))
            rew = row["rewards"]
            rewards.append(
                [
                    rew[row["legal"].index(fit["best2"])],
                    np.mean([rew[row["legal"].index(b)] for b in best]),
                ]
            )
        return {
            "boards": len(group),
            "neural2_in_legacy0_best_set": sum(matches),
            "tau_b_distribution": describe(numeric(tau)),
            "mean_immediate_score_neural2_legacy0": np.mean(rewards, axis=0).tolist(),
        }

    return {
        "all": summarize(rows),
        "by_pre_tile": {
            k: summarize(v) for k, v in by(rows, lambda r: r["pre_tile_bucket"]).items()
        },
        "by_empty": {k: summarize(v) for k, v in by(rows, lambda r: r["pre_empty"]).items()},
    }
