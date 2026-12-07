"""Verify all6000 tapes and freeze complete states for the separate evaluation phase."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.game import unbinary
from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import Learner
from scripts.phase724_guard import ROOT, RUN


def main():
    plan = read("artifacts/phase723/plan.json")
    results = {}
    models = []
    starts = {}
    initial = {}
    for s in read(ROOT / "registration.json")["specs"]:
        folder = RUN / "study" / s["id"]
        summary = read(folder / "summary.json")
        games = []
        for ref, row in Store(folder / "games").iter_records():
            slot = ref["index"]
            g = row["game"]
            verified_replay(g, plan, s["id"], slot, s["game_seeds"][slot])
            assert starts.setdefault(g["seed"], g["start"]["board"]) == g["start"]["board"]
            games.append(g)
        assert len(games) == 500
        records = Store(folder / "checkpoints").load()
        _, cp = next((ref, row) for ref, row in records if ref["index"] == 500)
        learner = Learner(s, plan)
        learner.restore(cp["learner"])
        assert cp["complete_games"] == 500 and cp["active"] is None
        assert sha(learner.raw()) == summary["model_sha256"]
        if not s["replay"]:
            assert learner.updates == learner.steps
        else:
            assert learner.updates == max(0, learner.steps // 16 - 63)
        model_path = folder / "models/00500-00000.data"
        assert sha(unbinary(read(model_path)["weights"])) == summary["model_sha256"]
        first = read(folder / "models/00000-00000.data")["sha256"]
        key = (s["block"], s["table"])
        assert initial.setdefault(key, first) == first
        models.append(
            {
                "id": s["id"],
                "spec": s,
                "path": model_path.as_posix(),
                "model_sha256": summary["model_sha256"],
                "container_sha256": sha(model_path.read_bytes()),
                "initial_sha256": first,
                "checkpoint_path": (folder / "checkpoints/00500-00000.data").as_posix(),
                "checkpoint_sha256": sha((folder / "checkpoints/00500-00000.data").read_bytes()),
                "cpu_seconds": summary["cpu_seconds"],
                "next_game_seed": s["game_seeds"][-1] + 1,
            }
        )
        results[s["id"]] = {
            **summary,
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            **summarize_games(games),
            "maximum_tile": max(g["max_tile"] for g in games),
            "blocks": [summarize_games(games[i : i + 100]) for i in range(0, 500, 100)],
            "best": int(np.argmax([g["score"] for g in games])),
            "high": [i for i, g in enumerate(games) if g["max_tile"] >= 512],
            "diagnostics": [r for _, r in Store(folder / "diagnostics").iter_records()],
        }
        print(s["id"], "500 replays and full checkpoint verified", flush=True)
    assert len(starts) == 1500 and len(models) == 12
    write_json(
        ROOT / "results.json",
        {"training": results, "replays_verified": 6000, "evaluation_games": 0},
    )
    write_json(
        ROOT / "phase725-handoff.json",
        {
            "models": models,
            "evaluation_started": False,
            "evaluation_games_executed": 0,
            "evaluation_seeds": plan["evaluation_seeds"],
            "depth": 2,
            "epsilon": 0,
            "weight_updates": False,
            "step_cap": 12000,
            "games_per_condition": 200,
            "total_evaluation_games": 2400,
            "primary": plan["primary"],
            "bootstrap_seed": plan["bootstrap_seed"],
            "bootstrap_draws": 20000,
            "multiplicity": plan["multiplicity"],
            "uncertainty_units": "shared seeds separately from3 independent initialization blocks",
            "training_games": 6000,
            "complete_final_checkpoints": 12,
            "formal_evaluation_games": 0,
            "source_learner_sha256": read(ROOT / "registration.json")["learner_source_sha256"],
        },
    )
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for cell in "ABCD":
        ax.plot(
            [100, 200, 300, 400, 500],
            np.mean(
                [[r["mean_score"] for r in results[f"{cell}-{b}"]["blocks"]] for b in range(3)],
                axis=0,
            ),
            marker="o",
            label=cell,
        )
    ax.set(
        xlabel="Training games",
        ylabel="Training score, mean100-game block",
        title="Learning only; independent strategy performance unmeasured",
    )
    ax.legend()
    fig.savefig(ROOT / "growth-games.png", dpi=150)
    for line, cell in zip(ax.lines, "ABCD", strict=True):
        line.set_xdata(
            np.mean(
                [
                    [
                        results[f"{cell}-{b}"]["cpu_seconds"] * n / 500
                        for n in [100, 200, 300, 400, 500]
                    ]
                    for b in range(3)
                ],
                axis=0,
            )
        )
    ax.relim()
    ax.autoscale_view()
    ax.set_xlabel("Training CPU seconds (block time interpolated)")
    fig.savefig(ROOT / "growth-cpu.png", dpi=150)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    main()
