"""Read-only replay, visit distributions and deterministic diagnostic sampling."""

import hashlib
import heapq
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import ranks, tiles
from learning_2048_phase6.kernel import candidates

OUT = Path("artifacts/phase712")
STAGES = ("pre", "after", "post")
TILES = (128, 256, 512, 1024, 2048)
SCALE = 1024
CORNERS = (0, 3, 12, 15)


@njit(cache=True)
def legal_count(board):
    mask = 0
    for i in range(16):
        tile = board[i]
        if tile:
            if i >= 4 and (board[i - 4] == 0 or board[i - 4] == tile):
                mask |= 1
            if i % 4 < 3 and (board[i + 1] == 0 or board[i + 1] == tile):
                mask |= 2
            if i < 12 and (board[i + 4] == 0 or board[i + 4] == tile):
                mask |= 4
            if i % 4 and (board[i - 1] == 0 or board[i - 1] == tile):
                mask |= 8
    return (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + (mask >> 3)


@njit(cache=True)
def replay_tape(initial, tape):
    board = initial.copy()
    pre = np.empty((len(tape) + 1, 16), np.int8)
    after = np.empty((len(tape), 16), np.int8)
    scores = np.zeros(len(tape) + 1, np.int64)
    pre[0] = board
    for i, byte in enumerate(tape):
        boards, rewards, mask = candidates(board)
        action = byte & 3
        cell = (byte >> 2) & 15
        if byte & 128 or not mask[action]:
            raise ValueError("Invalid saved action")
        board = boards[action]
        if board[cell]:
            raise ValueError("Saved spawn overwrites a tile")
        after[i] = board
        board[cell] = 1 + ((byte >> 6) & 1)
        pre[i + 1] = board
        scores[i + 1] = scores[i] + rewards[action]
    return pre, after, scores


def replay(record, cap):
    tape = np.frombuffer(unbinary(record["moves_b64"]), np.uint8)
    if len(tape) != record["step_count"] or not 1 <= len(tape) <= cap:
        raise ValueError("Invalid saved step count")
    pre, after, scores = replay_tape(ranks(record["start"]["board"]), tape)
    peaks = pre.max(axis=1)
    milestones = [(int(i), 1 << int(peaks[i])) for i in np.flatnonzero(np.diff(peaks) > 0) + 1]
    natural = legal_count(pre[-1]) == 0
    if (
        tiles(pre[-1]) != record["finish"]["board"]
        or scores[-1] != record["score"]
        or 1 << int(peaks[-1]) != record["max_tile"]
        or milestones != [(m["step"], m["tile"]) for m in record["milestones"]]
        or record["end_reason"] != ("natural_game_over" if natural else "step_cap")
        or (not natural and len(tape) != cap)
    ):
        raise ValueError("Saved replay final state differs")
    return pre, after, scores, tape, natural


@njit(cache=True)
def features(boards):
    # Columns: max rank, category, empty, legal, corner, positions 0..15, ranks 0..17+.
    rows = np.zeros((len(boards), 39), dtype=np.int16)
    codes = np.zeros(len(boards), dtype=np.int64)
    for i, board in enumerate(boards):
        maximum = board.max()
        bucket = min(4, max(0, maximum - 7))
        rows[i, 0] = maximum
        rows[i, 1] = bucket
        region = 0
        for cell, rank in enumerate(board):
            rows[i, 21 + min(17, rank)] += 1
            if rank == maximum:
                rows[i, 5 + cell] = 1
                edge_rows = cell < 4 or cell >= 12
                edge_columns = cell % 4 == 0 or cell % 4 == 3
                if edge_rows and edge_columns:
                    rows[i, 4] = 1
                    region |= 1
                elif edge_rows or edge_columns:
                    region |= 2
                else:
                    region |= 4
        empty = rows[i, 21]
        legal = legal_count(board)
        rows[i, 2] = empty
        rows[i, 3] = legal
        code = ((bucket * 17 + empty) * 5 + legal) * 8 + region
        for rank in range(1, 18):
            code = code * 3 + min(2, rows[i, 21 + rank])
        codes[i] = code
    return rows, codes


class Visit:
    def __init__(self):
        self.boards = np.zeros(5, np.int64)
        self.game_weighted = np.zeros(5)
        self.empties = np.zeros((5, 17), np.int64)
        self.legal = np.zeros((5, 5), np.int64)
        self.tiles = np.zeros((5, 18), np.int64)
        self.positions = np.zeros((5, 16), np.int64)
        self.corner = np.zeros(5, np.int64)
        self.score = np.zeros(5, np.int64)
        self.steps = np.zeros(5, np.int64)

    def add(self, rows, scores, steps):
        groups = rows[:, 1]
        counts = np.bincount(groups, minlength=5)
        self.boards += counts
        self.game_weighted += counts / len(rows)
        self.empties += np.bincount(17 * groups + rows[:, 2], minlength=85).reshape(5, 17)
        self.legal += np.bincount(5 * groups + rows[:, 3], minlength=25).reshape(5, 5)
        np.add.at(self.tiles, groups, rows[:, 21:])
        np.add.at(self.positions, groups, rows[:, 5:21])
        np.add.at(self.corner, groups, rows[:, 4])
        np.add.at(self.score, groups, scores)
        np.add.at(self.steps, groups, steps)

    def export(self, games):
        output = {key: data.tolist() for key, data in vars(self).items()}
        output["game_weighted_fraction"] = (self.game_weighted / games).tolist()
        del output["game_weighted"]
        return output


class Cohort:
    def __init__(self):
        self.stages = {key: Visit() for key in STAGES}
        self.games = self.natural = self.moves = 0
        self.random_actions = self.min_random_at_high_tile = self.max_random_at_high_tile = 0
        self.reached = np.zeros(5, np.int64)
        self.survival = [[] for _ in TILES]

    def add(self, pre, after, scores, natural, random_delta):
        pre_post, _ = features(pre)
        after_rows, codes = features(after)
        moves = len(after)
        step = np.arange(moves)
        self.games += 1
        self.natural += int(natural)
        self.moves += moves
        self.stages["pre"].add(pre_post[:-1], scores[:-1], step)
        self.stages["after"].add(after_rows, scores[1:], step + 1)
        self.stages["post"].add(pre_post[1:], scores[1:], step + 1)
        for i, rank in enumerate(range(7, 12)):
            first = int(np.searchsorted(pre_post[:, 0], rank))
            if first <= moves:
                self.reached[i] += 1
                self.survival[i].append(moves - first)
        if random_delta is not None:
            high = int(np.count_nonzero(pre_post[:-1, 0] >= 10))
            self.random_actions += random_delta
            self.min_random_at_high_tile += max(0, random_delta - (moves - high))
            self.max_random_at_high_tile += min(random_delta, high)
        return pre_post[:-1], after_rows, codes

    def export(self):
        return {
            "games": self.games,
            "natural": self.natural,
            "moves": self.moves,
            "reached": self.reached.tolist(),
            "remaining_steps_after_first_reach_by_game": self.survival,
            "recorded_random_actions": self.random_actions,
            "random_actions_on_1024_preboard_bounds": [
                self.min_random_at_high_tile,
                self.max_random_at_high_tile,
            ],
            "visits": {key: value.export(self.games) for key, value in self.stages.items()},
        }


@dataclass
class Position:
    step: int
    board: np.ndarray
    after: np.ndarray
    spawned: np.ndarray
    action: int
    remaining: int
    future: float
    natural: bool
    empty: int
    legal: int
    after_bucket: int
    spawned_legal: int


def keyed(seed, *parts):
    payload = "|".join(str(value) for value in (seed, *parts)).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


class Sample:
    def __init__(self, plan):
        self.plan = plan
        self.heaps = [[] for _ in range(5)]
        self.eligible_games = np.zeros(5, np.int64)
        self.eligible_boards = np.zeros(5, np.int64)

    def add(self, group, slot, seed, replayed, pre_rows, after_rows):
        pre, after, scores, tape, natural = replayed
        for bucket, heap in enumerate(self.heaps):
            where = np.flatnonzero(pre_rows[:, 1] == bucket)
            if not len(where):
                continue
            self.eligible_games[bucket] += 1
            self.eligible_boards[bucket] += len(where)
            key = -keyed(self.plan["sampling_seed"], group, bucket, seed)
            cap = self.plan["stratum_games"][bucket]
            if len(heap) == cap and (key, slot) <= heap[0][:2]:
                continue
            rng = np.random.default_rng(
                keyed(self.plan["sampling_seed"], group, bucket, seed, "step")
            )
            n = min(len(where), self.plan["positions_per_game"][bucket])
            picks = []
            for step in sorted(rng.choice(where, n, replace=False)):
                picks.append(
                    Position(
                        int(step),
                        pre[step].copy(),
                        after[step].copy(),
                        pre[step + 1].copy(),
                        int(tape[step]) & 3,
                        len(tape) - int(step) - 1,
                        float((scores[-1] - scores[step + 1]) / SCALE),
                        natural,
                        int(pre_rows[step, 2]),
                        int(pre_rows[step, 3]),
                        int(after_rows[step, 1]),
                        int(legal_count(pre[step + 1])),
                    )
                )
            if len(heap) == cap:
                heapq.heapreplace(heap, (key, slot, seed, picks))
            else:
                heapq.heappush(heap, (key, slot, seed, picks))

    def counts(self):
        return [
            {
                "eligible_games": int(self.eligible_games[i]),
                "eligible_boards": int(self.eligible_boards[i]),
                "sample_games": len(heap),
                "sample_boards": sum(len(entry[-1]) for entry in heap),
            }
            for i, heap in enumerate(self.heaps)
        ]


class Coverage:
    def __init__(self):
        self.totals = np.zeros((5, 3), np.int64)
        self.game_weighted = np.zeros((5, 3))
        self.games = 0
        self.ranges = Counter()

    def add(self, rows, codes, lookup, ceiling):
        freq = np.array([lookup[int(code)] for code in codes], dtype=np.int64)
        bins = np.where(freq == 0, 0, np.where(freq <= ceiling, 1, 2))
        counts = np.bincount(3 * rows[:, 1] + bins, minlength=15).reshape(5, 3)
        self.totals += counts
        self.game_weighted += counts / len(rows)
        self.games += 1
        for bucket, empty, category in zip(rows[:, 1], rows[:, 2], bins, strict=True):
            self.ranges[int(bucket), int(empty), int(category)] += 1

    def export(self):
        return {
            "counts_by_bucket_0_1to4_gt4": self.totals.tolist(),
            "game_weighted_joint_fraction": (self.game_weighted / self.games).tolist(),
            "counts_by_bucket_empty_category": [
                [*key, value] for key, value in sorted(self.ranges.items())
            ],
        }
