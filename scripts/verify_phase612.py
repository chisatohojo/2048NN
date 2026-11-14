"""Verify independent evaluation ledger and frozen inputs without replay."""

import hashlib
import json
import math
import subprocess
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = json.loads(Path("configs/phase612-preregistration.json").read_text())
    committed = json.loads(
        subprocess.check_output(
            [
                "git",
                "show",
                "2d0cf2e6e7a57bc1265fe73274e7aaba794c11af:configs/phase612-preregistration.json",
            ]
        )
    )
    if plan != committed:
        raise ValueError("Preregistration differs from committed plan")
    prior = json.loads(Path("configs/phase611-plan.json").read_text())
    if (
        plan["teachers"] != prior["teachers"]
        or plan["threshold"] != prior["threshold"]
        or plan["budget"] != prior["budget"]
    ):
        raise ValueError("Phase 6.11 model or search settings differ")
    for path, digest in plan["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Registered source differs: {path}")
    for item in plan["teachers"].values():
        if sha(item["path"]) != item["sha256"]:
            raise ValueError("Teacher differs")
    benchmark = json.loads(Path("artifacts/phase612/benchmark.json").read_text())
    if sha(benchmark["positions_path"]) != benchmark["positions_sha256"]:
        raise ValueError("Benchmark data differs")
    seeds = plan["evaluation_seeds"]
    if len(seeds) != 1000 or len(set(seeds)) != 1000:
        raise ValueError("Evaluation seed count or uniqueness differs")
    forbidden = set(
        json.loads(Path("configs/phase4-preregistration.json").read_text())["game_seeds"]
    )
    forbidden.update(json.loads(Path("configs/phase65-preregistration.json").read_text())["seeds"])
    for path, start, count in (
        ("configs/phase66-plan.json", "evaluation.seed_start", 1000),
        ("configs/phase67-preregistration.json", "evaluation.seed_start", 200),
        ("configs/phase68-plan.json", "evaluation_seed_start", 200),
        ("configs/phase610-plan.json", "seeds.evaluation", 200),
        ("configs/phase611-plan.json", "evaluation_seed_start", 200),
    ):
        obj = json.loads(Path(path).read_text())
        for key in start.split("."):
            obj = obj[key]
        forbidden.update(range(obj, obj + count))
    if set(seeds) & forbidden:
        raise ValueError("Prior evaluation seed reused")
    root = Path("runs/phase612-independent")
    if (root / "active.lock").exists() or (root / "active-game.json").exists():
        raise ValueError("Unresolved process lock or game marker")
    journal = root / "events.jsonl"
    rows = [json.loads(x) for x in journal.read_text().splitlines()]
    events = {x["id"]: x for x in rows}
    if len(rows) != 10000 or len(events) != len(rows):
        raise ValueError("Missing or duplicate event")
    expected = [f"{j}/{i}/{c}" for j in range(1000) for i in range(5) for c in "BC"]
    if [r["id"] for r in rows] != expected:
        raise ValueError("Execution order differs from registration")
    previous = plan["preflight_seconds"]
    for j, seed in enumerate(seeds):
        for i in range(5):
            for c in "BC":
                r = events[f"{j}/{i}/{c}"]
                if (
                    r["seed"] != seed
                    or r["model"] != i
                    or r["condition"] != c
                    or r["over"] == r["truncated"]
                    or r["reached"]
                    or not 0 < r["steps"] <= plan["max_steps"]
                    or r["aborts"] > r["triggers"]
                    or r["triggers"] > r["steps"]
                    or not math.isfinite(r["inference_seconds"])
                    or r["inference_seconds"] < 0
                    or r["elapsed"] < previous
                    or r["elapsed"] > plan["limits"]["seconds"]
                    or r["rss"] > plan["limits"]["rss_bytes"]
                    or len(r["action_sha256"]) != 64
                    or (c == "C" and r["max_nodes"] > plan["budget"])
                    or (c == "B" and (r["triggers"] or r["aborts"]))
                ):
                    raise ValueError(f"Invalid event {r['id']}")
                previous = r["elapsed"]
    result = {
        "registered_sources_verified": len(plan["source_sha256"]),
        "teachers_verified": len(plan["teachers"]),
        "distinct_game_seeds": len(seeds),
        "prior_evaluation_overlap": 0,
        "completed_seed_blocks": 1000,
        "evaluation_games": len(rows),
        "remaining_games": 0,
        "event_sha256": sha(journal),
        "elapsed_seconds_including_60s_preflight": max(x["elapsed"] for x in rows),
        "peak_sampled_rss_bytes": max(x["rss"] for x in rows),
        "run_bytes": sum(x.stat().st_size for x in root.rglob("*") if x.is_file()),
        "benchmark_data_sha256": sha(benchmark["positions_path"]),
    }
    target = Path("artifacts/phase612/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
