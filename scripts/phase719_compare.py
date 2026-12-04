"""Alternating paired costs to separate implementation gains from system drift."""

import json
from pathlib import Path

import numpy as np

from learning_2048.afterstate import local_fast, local_value
from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.training import target_values
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase716_learning import LocalLearner, local_search
from scripts.phase716_technical import compare_state
from scripts.phase718_study import lineage, registered
from scripts.phase719_guard import ROOT
from scripts.phase719_learning import FastLocalLearner
from scripts.phase719_profile import benchmark, configure, fixture
from scripts.phase719_technical import bitwise


def main():
    configure()
    config = json.loads(Path("configs/phase719-plan.json").read_bytes())
    plan, _ = registered()
    spec = lineage("phase719-profile", config["technical_seed_base"], 24)
    saved = fixture()
    boards = np.array(saved["boards"], np.int8)
    arrays = local_value.unpack(unbinary(saved["state"]["online"]))
    choices = [candidates(b) for b in boards[:16]]
    learners = [LocalLearner(spec, plan), FastLocalLearner(spec, plan)]
    for learner in learners:
        learner.restore(saved["state"])
    row = learners[0].replay.data[0].copy()

    def update(learner):
        learner.steps += (-learner.steps - 1) % plan["update_every"]
        return learner.observe(*row)

    calls = []
    for learner, predict, search, first in zip(
        learners,
        (local_value.predict, local_fast.predict),
        (local_search, local_fast.search),
        (local_value.first_layer, local_fast.first_layer),
        strict=True,
    ):
        calls.append(
            {
                "value_1": lambda predict=predict: predict(boards[:1], arrays),
                "value_128": lambda predict=predict: predict(boards, arrays),
                "local_numpy_128": lambda first=first: first(boards, *arrays[:2]),
                "neural1_16": lambda search=search: [search(c, arrays, 1) for c in choices],
                "neural2_16": lambda search=search: [search(c, arrays, 2) for c in choices],
                "td_target_128": lambda learner=learner: target_values(learner.target, boards),
                "td_update_128": lambda learner=learner: update(learner),
            }
        )
    rounds = []
    for round_id in range(config["profile_rounds"]):
        costs = [{}, {}]
        for key in calls[0]:
            for index in (0, 1) if round_id % 2 == 0 else (1, 0):
                costs[index][key] = benchmark(calls[index][key], config["profile_repeats"])
        compare_state(learners[0].snapshot(), learners[1].snapshot())
        rounds.append(
            {
                "old": costs[0],
                "optimized": costs[1],
                "ratios": {
                    key: costs[1][key]["total_ns"] / costs[0][key]["total_ns"] for key in calls[0]
                },
            }
        )
    bitwise(learners[0].online.weights(), learners[1].online.weights())
    result = {
        "rounds": rounds,
        "input_sha256": saved["boards_sha256"],
        "evaluation_ratio": max(r["ratios"]["neural2_16"] for r in rounds),
        "same_state_after_updates": True,
        "measurement": "alternating paired total time; same arrays, fixed 64 repeats",
    }
    write_json(ROOT / "paired-costs.json", result)
    print(f"Paired evaluation new/old={result['evaluation_ratio']:.4f}", flush=True)


if __name__ == "__main__":
    main()
