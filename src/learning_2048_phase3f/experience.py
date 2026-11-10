"""Frozen teachers generate an entire immutable game before either learner runs."""

import hashlib
import struct
from dataclasses import dataclass

import numpy as np
from numba import njit

from learning_2048_phase3d.kernel import values
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import line_tables


@njit(cache=True)
def generate(weights, packed, rewards, chance, uniforms, bonus, cap):
    states = np.zeros((cap + 1, 16), np.int8)
    afters = np.zeros((cap + 1, 16), np.int8)
    actions = np.full(cap + 1, -1, np.int8)
    gains = np.zeros(cap + 1, np.int64)
    first = np.zeros(cap + 1, np.bool_)
    states[0] = old.spawn(
        old.spawn(states[0], chance[0, 0], chance[0, 1]), chance[1, 0], chance[1, 1]
    )
    for t in range(cap + 1):
        boards, scores, legal = old.candidates(states[t], packed, rewards)
        q = values(weights, states[t], boards, scores, legal, bonus)
        a = old.choose(q, legal, uniforms[t])
        actions[t] = a
        afters[t] = boards[a]
        gains[t] = scores[a]
        first[t] = np.max(states[t]) < 11 and np.max(afters[t]) >= 11
        if t == cap:
            return states, afters, actions, gains, first, cap, False, False
        states[t + 1] = old.spawn(afters[t], chance[t + 2, 0], chance[t + 2, 1])
        _, _, next_legal = old.candidates(states[t + 1], packed, rewards)
        won = first[t]
        if won or not next_legal.any():
            return states, afters, actions, gains, first, t + 1, True, won
    raise RuntimeError("Unreachable")


@dataclass(frozen=True)
class Experience:
    seed: int
    teacher: str
    states: np.ndarray
    afters: np.ndarray
    actions: np.ndarray
    gains: np.ndarray
    first_wins: np.ndarray
    length: int
    terminated: bool
    won: bool

    def payload(self):
        # Explicit field order, shapes, integer endianness; includes terminal sentinels.
        header = struct.pack(
            "<QIBBB", self.seed, self.length, self.teacher == "B1", self.terminated, self.won
        )
        return header + b"".join(
            a.tobytes(order="C")
            for a in (
                self.states,
                self.afters,
                self.actions,
                self.gains.astype("<i8", copy=False),
                self.first_wins,
            )
        )

    def digest(self):
        return hashlib.sha256(self.payload()).hexdigest()

    def record(self, *, transitions=False):
        r = {
            "seed": self.seed,
            "teacher": self.teacher,
            "length": self.length,
            "score": int(self.gains[: self.length].sum()),
            "won": self.won,
            "terminated": self.terminated,
            "truncated": not self.terminated,
            "first_win_events": int(self.first_wins[: self.length].sum()),
            "max_tile": 1 << int(self.states[self.length].max()),
            "experience_sha256": self.digest(),
        }
        if transitions:
            r["transitions"] = [
                {
                    "step": t,
                    "before_ranks": self.states[t].tolist(),
                    "action": int(self.actions[t]),
                    "after_ranks": self.afters[t].tolist(),
                    "merge_score": int(self.gains[t]),
                    "next_state_ranks": self.states[t + 1].tolist(),
                    "next_action": int(self.actions[t + 1]),
                    "next_after_ranks": self.afters[t + 1].tolist(),
                    "next_merge_score": int(self.gains[t + 1]),
                    "first_win": bool(self.first_wins[t]),
                    "next_first_win": bool(self.first_wins[t + 1]),
                    "terminated": bool(self.terminated and t + 1 == self.length),
                    "truncated": bool(not self.terminated and t + 1 == self.length),
                }
                for t in range(self.length)
            ]
        return r


def frozen_game(teachers, seed, *, max_steps=2000):
    if type(seed) is not int or seed < 0 or not 1 <= max_steps <= 2000:
        raise ValueError("Valid game seed and cap required")
    teacher = "A0" if np.random.default_rng(seed + 2**41).random() < 0.5 else "B1"
    policy = teachers[teacher]
    if policy.weights.flags.writeable:
        raise ValueError("Behavior weights must be read-only")
    chance = np.random.default_rng(seed).random((max_steps + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(max_steps + 1)
    result = generate(
        policy.weights, *line_tables(), chance, ties, policy.inference_bonus, max_steps
    )
    *arrays, length, terminated, won = result
    copied = []
    for a in arrays:
        a = np.ascontiguousarray(a[: length + 1]).copy()
        a.setflags(write=False)
        copied.append(a)
    return Experience(seed, teacher, *copied, int(length), bool(terminated), bool(won))
