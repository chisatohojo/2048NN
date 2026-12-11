"""Five future real rewards after an afterstate; delayed, ordered semi-gradient TD."""

import copy

import numpy as np

from scripts.phase723_learning import indices, tuple_predict
from scripts.phase728_run import CollectionLearner


class FiveStepLearner(CollectionLearner):
    """Actor remains the inherited depth-one epsilon-greedy actor."""

    def __init__(self, spec, plan):
        super().__init__(spec, plan)
        self.depth = 1
        self.delayed_queue = []

    def snapshot(self):
        return {**super().snapshot(), "delayed_queue": copy.deepcopy(self.delayed_queue)}

    def restore(self, row):
        super().restore(row)
        self.delayed_queue = copy.deepcopy(row.get("delayed_queue", []))

    def observe_real(self, after, normalized_reward, natural_terminal):
        self.steps += 1
        self.delayed_queue.append(
            {
                "after": after.tolist(),
                "reward": float(normalized_reward),
                "experience_step": self.steps,
            }
        )
        out = []
        weights = self.online.weight.detach().numpy()
        while self.delayed_queue and (natural_terminal or len(self.delayed_queue) >= 6):
            window = self.delayed_queue[:6]
            reward_sum = sum(x["reward"] for x in window[1:])
            bootstrap = (
                0.0
                if natural_terminal
                else float(tuple_predict(np.array([window[-1]["after"]], np.int8), weights)[0])
            )
            target = reward_sum + bootstrap
            oldest = window[0]
            board = np.array([oldest["after"]], np.int8)
            value = float(tuple_predict(board, weights)[0])
            error = target - value
            if not np.isfinite([reward_sum, bootstrap, value, error]).all():
                raise FloatingPointError(
                    "Nonfinite five-step TD; preserve queue without correction"
                )
            ids = indices(board)[0]
            before = weights[np.arange(17), ids].copy()
            for p, index in enumerate(ids):
                weights[p, index] = weights[p, index] + 0.1 * error / 17
            self.updates += 1
            self.delayed_queue.pop(0)
            out.append(
                {
                    "step": self.steps,
                    "experience_step": oldest["experience_step"],
                    "update": self.updates,
                    "td_abs": abs(error),
                    "loss": error**2 / 2,
                    "value": value,
                    "target": target,
                    "real_reward_sum": reward_sum,
                    "bootstrap": bootstrap,
                    "future_real_rewards": len(window) - 1,
                    "natural_terminal": bool(natural_terminal),
                    "gradient_l2": 17**0.5,
                    "addresses": ids.tolist(),
                    "numerical_changes": (before != weights[np.arange(17), ids]).tolist(),
                }
            )
        assert len(self.delayed_queue) <= 5
        return out
