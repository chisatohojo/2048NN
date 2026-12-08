"""Seal the budget HOLD without claiming any formal models or performance."""

# ruff: noqa: E501 -- fixed audit/report prose.
from pathlib import Path

from scripts.analyze_phase713 import verified_replay
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase728_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    gate = read(ROOT / "budget-gate-refined.json")
    assert gate["mode"] == "HOLD" and not gate["passed"]
    assert not (RUN / "study").exists() and not (RUN / "evaluation").exists()
    before = read(ROOT / "protection-before.json")
    after = read(ROOT / "protection-after.json")
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    q = read(ROOT / "quality-utf8.json")
    assert all(sha(Path(p).read_bytes()) == s for p, s in q["source_sha256"].items())
    reg = read(ROOT / "registration.json")
    tech = read(ROOT / "technical.json")
    assert tech["passed"]
    for spec in reg["specs"]:
        m = spec["parent"]
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
    for ref, row in [
        *Store(RUN / "technical").iter_records(),
        *Store(RUN / "cost-probes").iter_records(),
    ]:
        g = row["game"]
        verified_replay(g, {"step_cap": 12000}, g["individual_id"], ref["index"], g["seed"])
    resources = {p.name: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(not r["stop_reason"] for r in resources.values())
    assert all(
        r["returncode"] == 0
        for n, r in resources.items()
        if n != "research-technical-resources.json"
    )
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in RUN.glob("research-*.started"))
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": sum(
            r["cpu_seconds"] for r in [*tech["rows"], *read(ROOT / "cost-probes.json")["rows"]]
        ),
        "cpu_scope": "Twelve technical full-game intervals only, includes compilation/reference/A-compatibility overhead; partial resume/static checks and validation CPU unknown",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": sum(
            p.stat().st_size for base in (ROOT, RUN) for p in base.rglob("*") if p.is_file()
        ),
        "technical_games": 12,
        "technical_partial_resume_pairs": 2,
        "formal_training_games": 0,
        "formal_evaluation_games": 0,
    }
    old = read("artifacts/phase727/cost-accounting.json")
    costs = {k: old[k] for k in ("phase723", "phase724", "phase725", "phase726", "phase727")}
    terminal = read("runs/phase727/terminal-proof.json")
    costs["phase727"]["phase_seconds"] = terminal["phase_seconds"]
    costs["phase727"]["artifact_bytes"] = terminal["artifact_bytes"]
    costs["phase728"] = current
    total = {
        k: sum(row[k] for row in costs.values())
        for k in (
            "research_seconds",
            "phase_seconds",
            "recorded_cpu_seconds",
            "artifact_bytes",
            "technical_games",
            "formal_training_games",
            "formal_evaluation_games",
        )
    }
    total.update(
        max_rss_bytes=max(r["max_rss_bytes"] for r in costs.values()),
        cpu_is_recorded_component_lower_bound=True,
        discarded_prior_unsealed_attempts=1,
        technical_partial_resume_pairs=2,
    )
    costs["total"] = total
    write_json(ROOT / "cost-accounting-final.json", costs)
    audit = {
        "baseline": BASE,
        "status": "HOLD",
        "phase_complete": True,
        "reason": "Training alone fails conservative fixed budget gate",
        "parents": 3,
        "parent_hashes_unchanged": True,
        "models_trained": 0,
        "final_checkpoints_created": 0,
        "formal_replays_verified": 0,
        "technical_full_replays_verified": 12,
        "protected_assets": after,
        "all_research_intervals_sealed": True,
        "tests": 666,
        "quality": q,
        "preliminary_failure": "research-technical: saved tile values initially cast directly to int8; corrected exponent conversion; completed six technical games reused without replay; remaining checks passed",
        "phase729_started": False,
        "push_performed": False,
        **current,
    }
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and current["max_rss_bytes"] < 1024**3
        and current["artifact_bytes"] < 2 * 1024**3
    )
    write_json(ROOT / "completion-audit-final.json", audit)
    write_json(
        ROOT / "seed-usage-audit-final.json",
        {
            "formal_training_seeds_unused": True,
            "evaluation_seeds_unused": True,
            "technical_full_seeds": reg["technical_seeds"][:6] + reg["technical_seeds"][13:19],
            "partial_resume_pair_seeds": [reg["technical_seeds"][11], reg["technical_seeds"][12]],
            "formal_training_games": 0,
            "formal_evaluation_games": 0,
            "source_registration_sha256": sha((ROOT / "registration.json").read_bytes()),
        },
    )
    from scripts.phase728_report import render

    text = render(BASE, gate, current, total, after["unique_files"])
    report = Path("docs/phase728-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    write_json(ROOT / "closure-final.json", {**audit, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
