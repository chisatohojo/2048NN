"""Auditable timeline and tile trajectories for an archived 2048 film."""

import math

from learning_2048.rules import move


def motion(board, action):
    """Track each original tile to its destination, including both merge inputs."""
    lines = (
        [[r * 4 + c for r in range(4)] for c in range(4)],
        [[r * 4 + c for c in range(3, -1, -1)] for r in range(4)],
        [[r * 4 + c for r in range(3, -1, -1)] for c in range(4)],
        [[r * 4 + c for c in range(4)] for r in range(4)],
    )
    if action not in range(4):
        raise ValueError("Unknown action")
    paths = []
    for line in lines[action]:
        values = [(i, board[i]) for i in line if board[i]]
        i = target = 0
        while i < len(values):
            merged = i + 1 < len(values) and values[i][1] == values[i + 1][1]
            for source, tile in values[i : i + (2 if merged else 1)]:
                paths.append({"from": source, "to": line[target], "value": tile, "merge": merged})
            i += 2 if merged else 1
            target += 1
    after, reward, legal = move(tuple(board), action)
    return {"paths": paths, "after": list(after), "reward": reward, "legal": legal}


def goal_index(frames, target=4096):
    return next((i for i, f in enumerate(frames) if max(f["board"]) >= target), None)


def series(scores, maxima, steps):
    """Exact trailing-30 average, cumulative best and cumulative operations."""
    out, best, top, operations = [], 0, 0, 0
    for i, score in enumerate(scores):
        best, top = max(best, score), max(top, maxima[i])
        operations += steps[i]
        out.append(
            [score, sum(scores[max(0, i - 29) : i + 1]) / min(30, i + 1), best, top, operations]
        )
    return out


def validate_story(data):
    if data.get("schema") != 1 or data.get("main_lineage") != 0:
        raise ValueError("Unknown film schema or hidden main-lineage switch")
    previous = -1
    for scene in data["scenes"]:
        if not math.isfinite(scene["duration"]) or scene["duration"] <= 0:
            raise ValueError("Invalid scene duration")
        if scene["kind"] == "training":
            if scene["episode"] <= previous:
                raise ValueError("Training chronology must increase")
            previous = scene["episode"]
            if scene["depth"] != 1 or scene["lineage"] != 0:
                raise ValueError("Misrepresented training policy")
        if scene["kind"] == "attack":
            if scene["depth"] != 2 or scene["updates_enabled"]:
                raise ValueError("Final attack must use frozen two-step weights")
            frames = data["clips"][scene["clips"][0]]["frames"]
            goal = goal_index(frames)
            if goal is None or goal != len(frames) - 1:
                raise ValueError("Goal must be real and stop at its first occurrence")
    return True
