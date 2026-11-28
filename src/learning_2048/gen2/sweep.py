"""One private game state per slot, advanced by a deterministic single worker."""

import base64
import time

import numpy as np

from learning_2048.env import Game2048Env
from learning_2048.rules import move

from .game import _spawn_byte, event
from .network import Policy
from .replay import decode_game, require


class GameSlot:
    def __init__(self, slot, individual, seed, cap, saved=None):
        started = time.perf_counter_ns()
        self.slot, self.individual, self.seed, self.cap = slot, individual, seed, cap
        self.env = Game2048Env(terminate_on_win=False)
        self.policy = Policy(individual.genome)
        self.moves = bytearray()
        self.milestones = []
        self.ended = False
        self.inference_ns = self.compute_ns = 0
        if saved is None:
            obs, _ = self.env.reset(seed=seed)
            self.initial = obs.tolist()
            self.board = tuple(self.initial)
            self.maximum = max(self.initial)
        else:
            self.restore(saved)
        self.compute_ns += time.perf_counter_ns() - started

    @property
    def done(self):
        return self.ended or len(self.moves) == self.cap

    def restore(self, saved):
        require(
            saved["slot"] == self.slot
            and saved["individual_id"] == self.individual.id
            and saved["seed"] == self.seed
            and saved["generation"] == self.individual.generation,
            "In-flight game identity mismatch",
        )
        self.initial = saved["start"]["board"]
        self.board = tuple(saved["finish"]["board"])
        self.moves = bytearray(base64.b64decode(saved["moves_b64"], validate=True))
        self.milestones = saved["milestones"]
        self.maximum = saved["max_tile"]
        if self.moves:
            decode_game(saved, len(self.moves))
        else:
            require(self.board == tuple(self.initial) and saved["score"] == 0, "Bad initial state")
        require(len(self.moves) < self.cap and saved["end_reason"] == "step_cap", "Game ended")
        self.env.np_random = np.random.Generator(np.random.PCG64(0))
        self.env.np_random.bit_generator.state = saved["spawn_rng_final"]
        self.env._board = self.board
        self.env._ended = False
        self.env.won = self.maximum >= 2048
        self.env.score = saved["score"]
        self.inference_ns = saved["inference_ns"]
        self.compute_ns = saved["compute_ns"]

    def advance(self):
        require(not self.done, "Cannot advance a finished game")
        started = time.perf_counter_ns()
        choices = [move(self.board, action) for action in range(4)]
        mask = [choice[2] for choice in choices]
        inference = time.perf_counter_ns()
        action = self.policy.choose(self.board, mask)
        self.inference_ns += time.perf_counter_ns() - inference
        require(action is not None, "Unexpected terminal board")
        obs, _, self.ended, _, info = self.env.step(action)
        self.board = tuple(obs.tolist())
        self.moves.append(_spawn_byte(choices[action][0], self.board, action))
        if info["max_tile"] > self.maximum:
            self.maximum = info["max_tile"]
            self.milestones.append(event("tile_reached", step=len(self.moves), tile=self.maximum))
        self.compute_ns += time.perf_counter_ns() - started

    def frame(self):
        return {
            "board": list(self.board),
            "score": self.env.score,
            "max_tile": self.maximum,
            "step": len(self.moves),
        }

    def record(self):
        return {
            "schema_version": 1,
            "individual_id": self.individual.id,
            "generation": self.individual.generation,
            "seed": self.seed,
            "start": event("game_start", board=self.initial),
            "finish": event("game_end", board=list(self.board)),
            "moves_b64": base64.b64encode(self.moves).decode("ascii"),
            "milestones": self.milestones.copy(),
            "step_count": len(self.moves),
            "score": self.env.score,
            "max_tile": self.maximum,
            "end_reason": "natural_game_over" if self.ended else "step_cap",
            "spawn_rng_final": self.env.np_random.bit_generator.state,
        }

    def checkpoint(self):
        return {
            **self.record(),
            "slot": self.slot,
            "compute_ns": self.compute_ns,
            "inference_ns": self.inference_ns,
        }


def fixed_schedule(size, seeds):
    """Seed-major dispatch; canonical fitness inputs remain individual-major."""
    return [i * seeds + seed for seed in range(seeds) for i in range(size)]


def eligible_slot(waiting, active, seeds):
    owners = {slot // seeds for slot in active}
    return next((index for index, slot in enumerate(waiting) if slot // seeds not in owners), None)
