"""Segment execution, using the original frozen game kernel and bookkeeping."""

import hashlib

import numpy as np

from scripts.experiment_phase613 import rng_state
from scripts.phase613_core import advance


def segment(state, weights, chance, ties, elapsed, seconds=0.0):
    state = {**state, **{key: list(state[key]) for key in
                        ("actions", "ranks", "empty", "scores", "high")}}
    step = len(state["actions"])
    result = advance(weights, np.array(state["board"], dtype=np.int8), state["score"],
                     state["paid"], step, chance, ties, min(1000, 12000-step))
    board, score, paid, actions, ranks, empty, high, hs, hscore, scores, nodes, over = result
    state["board"], state["score"], state["paid"] = board.tolist(), int(score), bool(paid)
    for key, values in (("actions", actions), ("ranks", ranks), ("empty", empty),
                        ("scores", scores)):
        state[key].extend(values.tolist())
    state["nodes"] += int(nodes)
    state["over"] = bool(over)
    for k in range(2):
        if hs[k]:
            reach = int(hs[k])
            seed = state["seed"]
            state["high"].append({"tile": 1 << (13+k), "step": reach,
                "score": int(hscore[k]), "board": high[k].tolist(),
                "actions": state["actions"][:reach], "seed": seed,
                "chance_cursor": reach+2, "tie_cursor": reach, "model": state["model"],
                "chance_rng_state": rng_state(seed, 2*(reach+2)),
                "tie_rng_state": rng_state(seed+2**40, reach),
                "model_sha256": state["model_sha256"], "paid_2048": True})
    state["elapsed"] = elapsed
    state["inference_seconds"] += seconds
    return state


def event(state, rss):
    ranks = state["ranks"]
    steps = len(ranks)
    first = {str(1 << r): next((k+1 for k, v in enumerate(ranks) if v >= r), None)
             for r in (11, 12, 13, 14)}
    return {"id": state["id"], "seed": state["seed"], "model": state["model"],
            "steps": steps, "score": state["score"], "over": state["over"],
            "truncated": not state["over"], "first": first,
            "max_tile": 1 << max(ranks), "nodes": state["nodes"],
            "inference_seconds": state["inference_seconds"],
            "empty_by_1000": [state["empty"][k-1] for k in range(1000, steps+1, 1000)],
            "horizons": {str(k): {"observed_steps": min(k, steps),
                "max_tile": 1 << int(ranks[min(k, steps)-1]),
                "score": state["scores"][min(k, steps)-1],
                "empty": state["empty"][min(k, steps)-1],
                "already_over": state["over"] and steps <= k} for k in (4000, 8000, 12000)},
            "high": state["high"], "elapsed": state["elapsed"], "rss": rss,
            "action_sha256": hashlib.sha256(bytes(state["actions"])).hexdigest()}
