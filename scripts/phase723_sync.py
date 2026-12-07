"""Counter-primed unit fixtures for the499/500 target synchronization boundary."""

import torch

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase712_replay import replay
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT, RUN
from scripts.phase723_learning import Learner
from scripts.phase723_technical import same

torch.set_num_threads(1)
rows = []
plan = read(ROOT / "plan.json")
for s in plan["technical_specs"]:
    if not s["replay"]:
        continue
    learner = Learner(s, plan)
    fixture = None
    for _, row in Store(RUN / "technical" / s["id"] / "games").iter_records():
        pre, after, _, _, _ = replay(row["game"], 12000)
        for a, p in zip(after, pre[1:], strict=True):
            learner.replay.append(a, p)
            fixture = (a.copy(), p.copy())
            if learner.replay.size == 1024:
                break
        if learner.replay.size == 1024:
            break
    learner.steps = 1023
    learner.updates = 498
    with torch.no_grad():
        next(learner.online.parameters()).flatten()[0] += 0.001
    target = learner.target.weights()
    learner.observe(*fixture)
    assert learner.updates == 499 and learner.target.weights() == target
    for _ in range(16):
        learner.observe(*fixture)
    assert learner.updates == 500 and learner.target.weights() == learner.raw()
    restored = Learner(s, plan)
    restored.restore(learner.snapshot())
    same(learner, restored)
    rows.append(
        {
            "cell": s["cell"],
            "target_unchanged_at499": True,
            "target_matches_online_at500": True,
            "restored_exact": True,
        }
    )
write_json(
    ROOT / "sync-boundary-audit.json",
    {
        "rows": rows,
        "scope": "counter-primed technical unit fixtures, not500 real updates or gameplay",
        "new_games": 0,
    },
)
