"""Bounded background expectimax tasks for the spectator arena."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose
from learning_2048_phase61.interactive import NAMES, ranks
from learning_2048_phase64.expectimax import action_values_depth
from learning_2048_phase610.expectimax_fast import action_values2


def decision(weights, board, tie, goal, paid, optimized=False):
    started = time.perf_counter()
    current = ranks(board)
    boards, gains, legal = candidates(current)
    target = 0 if goal == 0 else goal.bit_length() - 1
    q, actual, nodes = (
        action_values2(weights, current, target, paid)
        if optimized
        else action_values_depth(weights, current, target, paid, 2)
    )
    if not np.array_equal(legal, actual) or not legal.any() or not np.isfinite(q[legal]).all():
        raise ValueError("Invalid search result")
    action = int(choose(q, legal, tie))
    choices = []
    for i in range(4):
        if not legal[i]:
            choices.append({"direction": NAMES[i], "legal": False})
            continue
        bonus = 4096 if not paid and max(boards[i]) >= 11 else 0
        gain = int(gains[i])
        choices.append(
            {
                "direction": NAMES[i],
                "legal": True,
                "merge": gain,
                "bonus": bonus,
                "value": float(q[i]) - gain - bonus,
                "total": float(q[i]),
            }
        )
    return {
        "action": action,
        "direction": NAMES[action],
        "choices": choices,
        "depth": 2,
        "search_engine": "optimized" if optimized else "reference",
        "seconds": time.perf_counter() - started,
        "nodes": int(nodes),
    }


class SearchPool:
    """One worker and at most 99 outstanding tasks, independent of the UI lock."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="2048-search")
        self.slots = threading.BoundedSemaphore(99)

    def submit(self, *args):
        if not self.slots.acquire(blocking=False):
            return None
        try:
            future = self.executor.submit(decision, *args)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        return future

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
