"""Game-unit summaries, competing first events, and prespecified examples."""

import io
import math
import zipfile

import numpy as np

from scripts.phase620_features import NAMES
from scripts.phase620_guard import RUN


def distribution(values):
    a = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(a):
        return {"n": 0}
    quantiles = np.quantile(a, [0, 0.25, 0.5, 0.75, 1]).tolist()
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        **dict(zip(("min", "q1", "median", "q3", "max"), quantiles, strict=True)),
    }


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [center - half, center + half]


def seed_domain(rows):
    start = rows[0]["seed"] - int(rows[0]["id"].split("/")[0])
    return list(range(start, start + 400))


def differences(rows):
    """One row/game; resample whole shared-seed blocks, retaining all models."""
    if not rows:
        return {}
    rng = np.random.default_rng(62020261124)
    seeds = seed_domain(rows)
    seed_map = {s: i for i, s in enumerate(seeds)}
    sums = np.zeros((len(seeds), 2, len(NAMES)))
    counts = np.zeros_like(sums)
    for row in rows:
        group = int(row["outcome"] == "success")
        for k, name in enumerate(NAMES):
            value = row["features"][name]
            if value is not None:
                sums[seed_map[row["seed"]], group, k] += value
                counts[seed_map[row["seed"]], group, k] += 1
    draws = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=2000)
    sampled_sums = (draws @ sums.reshape(len(seeds), -1)).reshape(2000, 2, len(NAMES))
    sampled_counts = (draws @ counts.reshape(len(seeds), -1)).reshape(2000, 2, len(NAMES))
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sampled_sums / sampled_counts
    diffs = means[:, 1] - means[:, 0]
    result = {}
    for k, name in enumerate(NAMES):
        valid = diffs[np.isfinite(diffs[:, k]), k]
        success = distribution([r["features"][name] for r in rows if r["outcome"] == "success"])
        failure = distribution([r["features"][name] for r in rows if r["outcome"] == "failure"])
        model_diffs = []
        for model in range(5):
            a = [
                r["features"][name]
                for r in rows
                if r["model"] == model
                and r["outcome"] == "success"
                and r["features"][name] is not None
            ]
            b = [
                r["features"][name]
                for r in rows
                if r["model"] == model
                and r["outcome"] == "failure"
                and r["features"][name] is not None
            ]
            model_diffs.append(float(np.mean(a) - np.mean(b)) if a and b else None)
        result[name] = {
            "success": success,
            "failure": failure,
            "success_minus_failure": success["mean"] - failure["mean"]
            if success["n"] and failure["n"]
            else None,
            "common_seed_bootstrap95": np.quantile(valid, [0.025, 0.975]).tolist()
            if len(valid)
            else None,
            "valid_bootstrap_draws": len(valid),
            "model_differences": model_diffs,
        }
    return result


def bucket(feature, value):
    if value is None:
        return "missing"
    if feature == "empty":
        return "0-2" if value <= 2 else "3-5" if value <= 5 else "6+"
    if feature == "legal":
        return "1" if value == 1 else "2" if value == 2 else "3-4" if value >= 3 else "0"
    if feature == "max_corner":
        return "corner" if value else "off_corner"
    if feature == "merge_max":
        return "0" if value == 0 else "1" if value == 1 else "2+"
    return "<=10" if value <= 10 else ">10"


def event(row):
    now = row["relative_step"]
    end = row["post_moves"]
    success = row["first8192_relative"]
    if success is not None and success <= now:
        return "already_success"
    if success is not None and success - now <= 500:
        return "8192_first"
    if row["natural_end"] and end - now <= 500:
        return "natural_end_first"
    if not row["natural_end"] and end - now < 500:
        return "censored"
    return "event_free_500"


def risk(rows):
    rows = [r for r in rows if not r["already_8192"]]
    result = {}
    for name in ("empty", "legal", "max_corner", "merge_max", "q_gap"):
        groups = {}
        for row in rows:
            groups.setdefault(bucket(name, row["features"][name]), []).append(row)
        result[name] = {}
        for key, members in sorted(groups.items()):
            events = {
                k: sum(event(r) == k for r in members)
                for k in ("8192_first", "natural_end_first", "censored", "event_free_500")
            }
            n = len(members)
            # Resample shared seed clusters within the fixed landmark risk set.
            seeds = seed_domain(members)
            data = np.array(
                [
                    [
                        sum(event(r) == "natural_end_first" for r in members if r["seed"] == s),
                        sum(r["seed"] == s for r in members),
                    ]
                    for s in seeds
                ]
            )
            rng = np.random.default_rng(62020261124)
            draws = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=2000)
            totals = draws @ data
            valid = totals[:, 1] > 0
            rates = totals[valid, 0] / totals[valid, 1]
            result[name][key] = {
                "games": n,
                "shared_seed_blocks": len({r["seed"] for r in members}),
                "bootstrap_domain_blocks": len(seeds),
                "valid_bootstrap_draws": int(valid.sum()),
                "events_within500": events,
                "natural_end_first_rate": events["natural_end_first"] / n,
                "common_seed_bootstrap95": np.quantile(rates, [0.025, 0.975]).tolist(),
                "remaining_to_natural_end": distribution(
                    [r["remaining_to_natural_end"] for r in members]
                ),
                "models": {
                    str(i): {
                        "games": sum(r["model"] == i for r in members),
                        "natural_end_first": sum(
                            r["model"] == i and event(r) == "natural_end_first" for r in members
                        ),
                    }
                    for i in range(5)
                },
            }
    return result


def summarize(games, observations):
    available = [r for r in observations if r["available"]]
    labels = list(dict.fromkeys(r["observation"] for r in observations))
    result = {
        "games": len(games),
        "successes": sum(g["outcome"] == "success" for g in games),
        "uncertainty": "2000 shared-seed cluster draws, five fixed models; model differences "
        "reported separately; not inference to new trained models; no independent-board tests",
        "models": {},
        "observations": {},
        "risk_sets": {},
        "paired_changes": {},
    }
    for i in range(5):
        group = [g for g in games if g["model"] == i]
        k = sum(g["outcome"] == "success" for g in group)
        result["models"][str(i)] = {
            "arrivals": len(group),
            "successes": k,
            "conditional_rate": k / len(group),
            "wilson95_reference_ignores_dependence": wilson(k, len(group)),
            "arrival_step": distribution([g["arrival_step"] for g in group]),
            "post_moves": distribution([g["post_moves"] for g in group]),
        }
    for label in labels:
        rows = [r for r in available if r["observation"] == label]
        item = {
            "available": len(rows),
            "missing": sum(r["observation"] == label and not r["available"] for r in observations),
            "already_8192": sum(r["already_8192"] for r in rows),
            "groups": {},
            "models": {},
        }
        for outcome in ("success", "failure", "censored"):
            group = [r for r in rows if r["outcome"] == outcome]
            item["groups"][outcome] = {
                "n": len(group),
                "features": {
                    name: distribution([r["features"][name] for r in group]) for name in NAMES
                },
            }
            item["groups"][outcome]["max_positions"] = {
                str(pos): sum(pos in r["max_positions"] for r in group) for pos in range(16)
            }
        for i in range(5):
            item["models"][str(i)] = {}
            for outcome in ("success", "failure"):
                group = [r for r in rows if r["model"] == i and r["outcome"] == outcome]
                item["models"][str(i)][outcome] = {
                    "n": len(group),
                    "features": {
                        name: distribution([r["features"][name] for r in group]) for name in NAMES
                    },
                }
        if label == "T+0":
            item["mean_differences"] = differences(rows)
        result["observations"][label] = item
        if label.startswith("T+"):
            result["risk_sets"][label] = risk(rows)
    initial = {r["id"]: r for r in available if r["observation"] == "T+0"}
    for label in ("T+100", "T+250", "T+500", "T+800", "T+1000"):
        rows = [r for r in available if r["observation"] == label]
        result["paired_changes"][label] = {}
        for outcome in ("success", "failure"):
            group = [r for r in rows if r["outcome"] == outcome]
            result["paired_changes"][label][outcome] = {
                "n": len(group),
                "changes": {
                    name: distribution(
                        [
                            r["features"][name] - initial[r["id"]]["features"][name]
                            for r in group
                            if r["features"][name] is not None
                            and initial[r["id"]]["features"][name] is not None
                        ]
                    )
                    for name in NAMES
                },
            }
    result["game_level_time_averages"] = {
        outcome: {
            name: distribution(
                [g["within_game_means"][name] for g in games if g["outcome"] == outcome]
            )
            for name in NAMES
        }
        for outcome in ("success", "failure")
    }
    return result


def examples(phase, games):
    from scripts.analyze_phase620 import observation

    ordered = sorted(games, key=lambda g: (g["seed"], g["model"]))
    success = [g for g in ordered if g["outcome"] == "success"]
    failure = [g for g in ordered if g["outcome"] == "failure"]
    choices = []
    if success:
        median = np.median([g["first8192_relative"] for g in success])
        chosen = min(success, key=lambda g: abs(g["first8192_relative"] - median))
        choices += [
            ("representative_success", chosen, 0),
            ("representative_success_8192", chosen, chosen["first8192_relative"]),
        ]
    if failure:
        chosen = min(failure, key=lambda g: g["example_candidates"]["arrival_empty"])
        choices.append(("crowded_at4096", chosen, 0))
        gradual = [g for g in failure if g["example_candidates"]["empty_change_500"] is not None]
        if gradual:
            chosen = min(gradual, key=lambda g: g["example_candidates"]["empty_change_500"])
            choices += [(f"empty_decrease_{k}", chosen, k) for k in (0, 100, 250, 500)]
    for field in ("blocked", "danger_survived"):
        candidates = [g for g in ordered if g["example_candidates"][field] is not None]
        if candidates:
            chosen = candidates[0]
            choices.append((field, chosen, chosen["example_candidates"][field]))
    result = []
    with zipfile.ZipFile(RUN / f"phase{phase}-trajectories.zip") as archive:
        for label, game, offset in choices:
            with np.load(io.BytesIO(archive.read(game["archive_key"]))) as saved:
                row = observation(
                    game,
                    label,
                    offset,
                    saved["boards"],
                    saved["scores"],
                    saved["features"],
                    saved["actions"],
                )
                row["board_4x4"] = np.array(row.pop("board_tiles")).reshape(4, 4).tolist()
                result.append(row)
    return result


def cross_phase(identities):
    result = {
        "pooling_used": False,
        "note": "Same five source model hashes; disjoint seed domains. "
        "Phase agreement is a replication across seeds conditional on these models.",
    }
    keys = list(identities)
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            a, b = identities[left], identities[right]
            result[f"{left}/{right}"] = {
                "same_model_hash_set": {r["model_sha256"] for r in a}
                == {r["model_sha256"] for r in b},
                "seed_overlap": len({r["seed"] for r in a} & {r["seed"] for r in b}),
                "source_game_overlap": len(
                    {(r["model_sha256"], r["seed"]) for r in a}
                    & {(r["model_sha256"], r["seed"]) for r in b}
                ),
                "prefix_action_sha_overlap": len(
                    {r["prefix_action_sha256"] for r in a} & {r["prefix_action_sha256"] for r in b}
                ),
            }
    return result
