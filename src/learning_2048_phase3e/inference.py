"""No TD update branch; immutable source metadata and read-only copied weights."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit

from learning_2048_phase3d.kernel import values
from learning_2048_phase3d.reward import transition
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import PATTERNS, RADIX, line_tables, ranks


@njit(cache=True)
def play(weights, packed, rewards, chance, policy, bonus):
    board = np.zeros(16, np.int8)
    board = old.spawn(board, chance[0, 0], chance[0, 1])
    board = old.spawn(board, chance[1, 0], chance[1, 1])
    actions = np.empty(len(policy), np.int8)
    score = total_bonus = events = 0
    paid = False
    first_1024 = -1
    opportunities = declined = strict = 0
    max_gap = merge_max = 0.0
    sum_abs_value = max_abs_value = max_abs_q = 0.0
    for step in range(len(policy)):
        boards, gains, legal = old.candidates(board, packed, rewards)
        q = values(weights, board, boards, gains, legal, bonus, paid)
        action = old.choose(q, legal, policy[step])
        actions[step] = action
        after = boards[action]
        best_win = -np.inf
        for a in range(4):
            if legal[a] and np.max(boards[a]) >= 11:
                best_win = max(best_win, q[a])
        if np.isfinite(best_win):
            opportunities += 1
            if np.max(after) < 11:
                declined += 1
                strict += int(q[action] > best_win)
                max_gap = max(max_gap, q[action] - best_win)
        estimate = 0.0 if np.max(after) >= 11 else old.value(weights, after)
        sum_abs_value += abs(estimate)
        max_abs_value = max(max_abs_value, abs(estimate))
        max_abs_q = max(max_abs_q, abs(q[action]))
        merge_max = max(merge_max, gains[action])
        _, extra, paid = transition(gains[action], np.max(board), np.max(after), True, paid, bonus)
        total_bonus += extra
        events += int(extra != 0)
        score += gains[action]
        board = old.spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        if first_1024 < 0 and np.max(board) >= 10:
            first_1024 = step + 1
        won = np.max(after) >= 11
        _, _, nl = old.candidates(board, packed, rewards)
        terminated = won or not nl.any()
        if terminated or step + 1 == len(policy):
            return (
                score,
                int(np.max(board)),
                step + 1,
                terminated,
                won,
                actions[: step + 1],
                total_bonus,
                events,
                first_1024,
                opportunities,
                declined,
                strict,
                max_gap,
                sum_abs_value,
                max_abs_value,
                max_abs_q,
                merge_max,
            )
    raise RuntimeError("Unreachable")


@dataclass(frozen=True)
class InferencePolicy:
    weights: np.ndarray
    inference_bonus: int
    max_steps: int
    source_weight_sha256: str
    training_config_json: str
    training_state_json: str
    source_class: str

    @classmethod
    def from_model(cls, model, *, inference_bonus):
        if type(inference_bonus) is not int or inference_bonus not in (0, 4096):
            raise ValueError("Only the registered inference bonuses are supported")
        w = np.array(model.weights, copy=True, order="C")
        if (
            w.shape != (len(PATTERNS), RADIX**4)
            or w.dtype != np.float32
            or not np.isfinite(w).all()
        ):
            raise ValueError("Invalid saved weight table")
        digest = hashlib.sha256(w.tobytes()).hexdigest()
        w.setflags(write=False)
        state = {k: v for k, v in model.__dict__.items() if k not in ("config", "weights")}
        return cls(
            w,
            inference_bonus,
            model.config.max_steps,
            digest,
            json.dumps(asdict(model.config), sort_keys=True),
            json.dumps(state, sort_keys=True),
            type(model).__name__,
        )

    def identity(self):
        return {
            "source_class": self.source_class,
            "source_weight_sha256": self.source_weight_sha256,
            "training_config": json.loads(self.training_config_json),
            "training_state": json.loads(self.training_state_json),
            "inference_bonus": self.inference_bonus,
            "weights_writeable": self.weights.flags.writeable,
        }

    def action_values(self, board):
        board = ranks(board)
        boards, gains, legal = old.candidates(board, *line_tables())
        return values(self.weights, board, boards, gains, legal, self.inference_bonus)

    def episode(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Nonnegative integer evaluation seed required")
        chance = np.random.default_rng(seed).random((self.max_steps + 2, 2))
        policy = np.random.default_rng(seed + 2**40).random(self.max_steps)
        r = play(self.weights, *line_tables(), chance, policy, self.inference_bonus)
        (
            score,
            maximum,
            length,
            terminated,
            won,
            actions,
            extra,
            events,
            first,
            opportunities,
            declined,
            strict,
            gap,
            sum_value,
            max_value,
            max_q,
            merge_max,
        ) = r
        return {
            "seed": seed,
            "score": score,
            "max_tile": 1 << maximum,
            "length": length,
            "terminated": bool(terminated),
            "truncated": not bool(terminated),
            "won": bool(won),
            "game_over": bool(terminated and not won),
            "td_abs_mean": 0.0,
            "actions": actions.tolist(),
            "learning_reward": score + extra,
            "bonus_reward": extra,
            "bonus_events": events,
            "first_1024_step": None if first < 0 else first,
            "win_opportunity_steps": opportunities,
            "declined_win_steps": declined,
            "strict_declines": strict,
            "max_decline_q_gap": gap,
            "sum_abs_afterstate_value": sum_value,
            "max_abs_afterstate_value": max_value,
            "max_abs_selected_q": max_q,
            "max_merge_reward": merge_max,
        }
