"""Playable rank board with the original RNG order and an immutable replay tape."""

import base64
import time
import zlib

import numpy as np
from numba import njit

from learning_2048.afterstate.search import choose, greedy, two_move
from learning_2048.afterstate.value import tiles
from learning_2048.gen2.game import event
from learning_2048.gen2.network import Policy
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose as choose_legacy
from learning_2048_phase14.kernel import spawn
from learning_2048_phase610.expectimax_fast import action_values2


def binary(raw):
    return base64.b64encode(raw).decode("ascii")


def unbinary(data):
    return base64.b64decode(data, validate=True)


@njit(cache=True)
def spawn_entry(afterstate, action, uniform_tile, uniform_cell):
    board = spawn(afterstate, uniform_tile, uniform_cell)
    index = -1
    for cell in range(16):
        if board[cell] != afterstate[cell]:
            if index != -1:
                raise ValueError("Multiple spawned tiles")
            index = cell
    if index < 0:
        raise ValueError("Missing spawned tile")
    return board, action | (index << 2) | ((board[index] == 2) << 6), np.max(board)


class Game:
    def __init__(self, seed, cap):
        self.seed = int(seed)
        self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros(16, np.int8)
        for _ in range(2):
            self.board = spawn(self.board, *self.rng.random(2))
        self.start = tiles(self.board)
        self.milestones = []
        self.tape = bytearray()
        self.score = 0
        self.maximum = int(self.board.max())
        self.terminal = False

    @property
    def done(self):
        return self.terminal or len(self.tape) == self.cap

    def apply(self, action, choices, enumerate_next=candidates):
        after, rewards, legal = choices
        if self.done or action is None or not 0 <= action < 4 or not legal[action]:
            raise ValueError("Invalid recorded action")
        following = after[action]
        board, packed, top = spawn_entry(following, action, *self.rng.random(2))
        self.tape.append(packed)
        self.board = board
        self.score += int(rewards[action])
        if top > self.maximum:
            self.milestones.append(event("tile_reached", step=len(self.tape), tile=1 << top))
            self.maximum = top
        next_choices = enumerate_next(board)
        self.terminal = not next_choices[2].any()
        return following, next_choices

    def snapshot(self):
        return {
            "seed": self.seed,
            "cap": self.cap,
            "rng": self.rng.bit_generator.state,
            "board": self.board.tolist(),
            "start": self.start,
            "milestones": self.milestones,
            "tape": binary(self.tape),
            "score": self.score,
            "maximum": self.maximum,
            "terminal": self.terminal,
        }

    @classmethod
    def restore(cls, row):
        game = cls(row["seed"], row["cap"])
        game.rng.bit_generator.state = row["rng"]
        game.board = np.array(row["board"], dtype=np.int8)
        game.start, game.milestones = row["start"], row["milestones"]
        game.tape = bytearray(unbinary(row["tape"]))
        game.score, game.maximum, game.terminal = row["score"], row["maximum"], row["terminal"]
        return game

    def record(self, name, episode):
        if not self.done:
            raise ValueError("Cannot seal a running game")
        return {
            "schema_version": 1,
            "individual_id": name,
            "generation": episode,
            "seed": self.seed,
            "start": event("game_start", board=self.start),
            "moves_b64": binary(self.tape),
            "milestones": self.milestones,
            "finish": event("game_end", board=tiles(self.board)),
            "step_count": len(self.tape),
            "score": self.score,
            "max_tile": 1 << self.maximum,
            "end_reason": "natural_game_over" if self.terminal else "step_cap",
            "spawn_rng_final": self.rng.bit_generator.state,
        }


def neural(parameters, depth):
    def decide(_board, choices, _tie_rng):
        if depth == 1:
            q = greedy(choices, parameters)
            nodes, leaves = 1, int(choices[2].sum())
        else:
            q, nodes, leaves = two_move(choices, parameters)
        return choose(q, choices[2]), nodes, leaves

    return decide


def genetic(genome):
    policy = Policy(genome)

    def decide(board, choices, _tie_rng):
        return policy.choose(tiles(board), choices[2]), 1, 0

    return decide


@njit(cache=True)
def legacy_pick(weights, board, uniform):
    q, mask, nodes = action_values2(weights, board, 0, np.max(board) >= 11)
    return choose_legacy(q, mask, uniform), nodes


def legacy(weights):
    def decide(board, _choices, tie_rng):
        action, nodes = legacy_pick(weights, board, tie_rng.random())
        return action, nodes, None

    return decide


def evaluate_game(game, name, slot, decide, guard):
    timings = []
    leaves = nodes = 0
    tie_rng = np.random.default_rng(game.seed + 2**40)
    choice_ns = 0

    def timed_choices(board):
        nonlocal choice_ns
        started = time.perf_counter_ns()
        result = candidates(board)
        choice_ns = time.perf_counter_ns() - started
        return result

    choices = timed_choices(game.board)
    while not game.done:
        if len(game.tape) % 128 == 0:
            guard()
        started = time.perf_counter_ns()
        action, n, count = decide(game.board, choices, tie_rng)
        timings.append(choice_ns + time.perf_counter_ns() - started)
        nodes += n
        leaves = None if count is None else leaves + count
        _, choices = game.apply(action, choices, timed_choices)
    return {
        "game": game.record(name, slot),
        "nodes": nodes,
        "leaves": leaves,
        "inference_ns": binary(zlib.compress(np.asarray(timings, dtype="<u8").tobytes(), 1)),
        "tie_rng_final": tie_rng.bit_generator.state,
    }


def decode_timing(result):
    return np.frombuffer(zlib.decompress(unbinary(result["inference_ns"])), dtype="<u8")
