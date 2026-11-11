"""Independent game states, shared immutable models, and bounded replay archives."""

import hashlib
import json
import secrets
import struct
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from learning_2048.env import Game2048Env
from learning_2048_phase3d.kernel import values
from learning_2048_phase3d.reward import transition
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase4.protocol import BONUSES, load, path_for
from learning_2048_phase14 import kernel
from learning_2048_phase14.mechanics import line_tables, ranks

NAMES = ("上", "右", "下", "左")
LABELS = {"A": "自律 A", "B": "自律 B", "C": "固定教師 C"}
FRAME = struct.Struct("<16BIb")
MAX_STEPS = 2000
MAX_ARCHIVES = 198
SEED_BASE = 10**15
SEED_RANGE = 10**12


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Models:
    """Index zero is a fixed rule; final-evaluation outcomes are never read."""

    def __init__(self):
        self.items = {}
        for family, bonus in BONUSES.items():
            path = path_for(family, 0)
            model = load(family, 0)
            policy = InferencePolicy.from_model(model, inference_bonus=bonus)
            self.items[family] = {
                "policy": policy,
                "file": path,
                "model_sha256": digest(path),
                "weight_sha256": policy.source_weight_sha256,
                "training_seed": model.config.seed,
            }

    def verify(self):
        for item in self.items.values():
            p = item["policy"]
            if (
                p.weights.flags.writeable
                or digest(item["file"]) != item["model_sha256"]
                or hashlib.sha256(p.weights.tobytes()).hexdigest() != item["weight_sha256"]
            ):
                raise RuntimeError("保存モデルまたは推論用重みが変更されました")
        return True


def decision(policy, board, tie):
    """The exact existing Q values select the action; components are display-only."""
    current = ranks(board)
    boards, gains, legal = kernel.candidates(current, *line_tables())
    q = values(policy.weights, current, boards, gains, legal, policy.inference_bonus)
    action = int(kernel.choose(q, legal, tie))
    choices = []
    for i in range(4):
        if not legal[i]:
            choices.append({"direction": NAMES[i], "legal": False})
            continue
        won = int(np.max(boards[i])) >= 11
        value = 0.0 if won else float(kernel.value(policy.weights, boards[i]))
        gain = int(gains[i])
        total = float(q[i])
        _, bonus, _ = transition(
            gain, int(np.max(current)), int(np.max(boards[i])), True, False, policy.inference_bonus
        )
        if not np.isclose(total, gain + value + bonus, rtol=0.0, atol=1e-7):
            raise RuntimeError("推論評価値の内訳が一致しません")
        choices.append(
            {
                "direction": NAMES[i],
                "legal": True,
                "merge": gain,
                "value": value,
                "bonus": int(bonus),
                "total": total,
            }
        )
    return {"action": action, "direction": NAMES[action], "choices": choices}


class SeedLedger:
    def __init__(self, root):
        self.folder = root / "seeds"
        self.folder.mkdir(parents=True, exist_ok=True)

    def reserve(self):
        for _ in range(100):
            seed = SEED_BASE + secrets.randbelow(SEED_RANGE)
            try:
                with (self.folder / str(seed)).open("x", encoding="ascii") as f:
                    f.write("phase5 spectator only\n")
                return seed
            except FileExistsError:
                continue
        raise RuntimeError("観戦seedを確保できません")


def pack_frame(board, score, action):
    return FRAME.pack(*ranks(board).tolist(), int(score), int(action))


def unpack_frame(frame):
    raw = FRAME.unpack(frame)
    return {
        "board": [0 if r == 0 else 1 << r for r in raw[:16]],
        "score": raw[16],
        "action": raw[17],
    }


class Game:
    def __init__(self, index, family, seed, model):
        self.index, self.family, self.seed, self.model = index, family, seed, model
        self.env = Game2048Env()
        board, _ = self.env.reset(seed=seed)
        self.board = tuple(int(x) for x in board)
        self.ties = np.random.default_rng(seed + 2**40).random(MAX_STEPS)
        self.moves = 0
        self.status = "playing"
        self.last_direction = None
        self.frames = [pack_frame(self.board, 0, -1)]
        self.next = decision(model["policy"], self.board, self.ties[0])

    def step(self):
        if self.status != "playing":
            return False
        chosen = self.next
        board, _, terminated, truncated, info = self.env.step(chosen["action"])
        if not info["moved"]:
            raise RuntimeError("不正操作を検出しました")
        self.board = tuple(int(x) for x in board)
        self.moves += 1
        self.last_direction = chosen["direction"]
        self.frames.append(pack_frame(self.board, info["score"], chosen["action"]))
        if terminated:
            self.status = "won" if info["won"] else "over"
        elif truncated or self.moves >= MAX_STEPS:
            self.status = "limit"
        self.next = (
            decision(self.model["policy"], self.board, self.ties[self.moves])
            if self.status == "playing"
            else None
        )
        return True

    def public(self, *, detail=False):
        out = {
            "index": self.index,
            "family": self.family,
            "label": LABELS[self.family],
            "seed": self.seed,
            "board": self.board,
            "score": self.env.score,
            "max_tile": max(self.board),
            "moves": self.moves,
            "status": self.status,
            "last_direction": self.last_direction,
        }
        if detail:
            out.update(
                {
                    "decision": self.next,
                    "model_sha256": self.model["model_sha256"],
                    "training_seed": self.model["training_seed"],
                }
            )
        return out

    def replay(self):
        return {
            "version": 1,
            "id": uuid.uuid4().hex,
            "family": self.family,
            "label": LABELS[self.family],
            "seed": self.seed,
            "status": self.status,
            "score": self.env.score,
            "max_tile": max(self.board),
            "moves": self.moves,
            "model_sha256": self.model["model_sha256"],
            "weight_sha256": self.model["weight_sha256"],
            "training_seed": self.model["training_seed"],
            "frames": [unpack_frame(f) for f in self.frames],
        }


class Archives:
    def __init__(self, root):
        self.folder = root / "history"
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, game):
        if len(list(self.folder.glob("*.json"))) >= MAX_ARCHIVES:
            return False
        item = game.replay()
        with (self.folder / f"{item['id']}.json").open("x", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return True

    def list(self):
        result = []
        for path in sorted(
            self.folder.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        ):
            with path.open(encoding="utf-8") as f:
                item = json.load(f)
            result.append(
                {
                    k: item[k]
                    for k in (
                        "id",
                        "family",
                        "label",
                        "seed",
                        "status",
                        "score",
                        "max_tile",
                        "moves",
                    )
                }
            )
        return result

    def get(self, item_id):
        if len(item_id) != 32 or any(c not in "0123456789abcdef" for c in item_id):
            raise ValueError("Invalid replay identifier")
        with (self.folder / f"{item_id}.json").open(encoding="utf-8") as f:
            return json.load(f)


class Arena:
    def __init__(self, models, root, *, count=99, mode="challenge", family="B"):
        if type(count) is not int or not 1 <= count <= 99:
            raise ValueError("ゲーム数は1〜99です")
        self.models, self.root, self.count = models, Path(root), count
        self.root.mkdir(parents=True, exist_ok=True)
        self.seeds, self.archives = SeedLedger(self.root), Archives(self.root)
        self.lock = threading.RLock()
        self.running = False
        self.record = True
        self.speed = 4
        self.selected = 0
        self.rounds = self.steps = 0
        self.step_seconds = 0.0
        self.message = ""
        self.mode, self.family = mode, family
        self.games = []
        self.restart(mode, family)

    def restart(self, mode, family):
        if mode not in ("challenge", "versus", "paired") or family not in LABELS:
            raise ValueError("不明なモードまたはモデルです")
        self.models.verify()
        # Paired mode intentionally shares one game seed across the three families.
        shared = (
            [self.seeds.reserve() for _ in range((self.count + 2) // 3)] if mode == "paired" else []
        )
        games = []
        for i in range(self.count):
            model_name = family if mode == "challenge" else ("A", "B", "C")[i % 3]
            seed = shared[i // 3] if mode == "paired" else self.seeds.reserve()
            games.append(Game(i, model_name, seed, self.models.items[model_name]))
        self.mode, self.family, self.running = mode, family, False
        self.rounds = self.steps = 0
        self.step_seconds = 0.0
        self.selected = 0
        self.message = ""
        self.games = games

    def step(self):
        started = time.perf_counter()
        advanced = 0
        for game in self.games:
            if game.step():
                advanced += 1
                if game.status != "playing" and self.record:
                    if not self.archives.save(game):
                        self.message = "履歴が上限に達したため、新しい履歴の保存を停止しました。"
        self.rounds += 1
        self.steps += advanced
        self.step_seconds += time.perf_counter() - started
        if not any(g.status == "playing" for g in self.games):
            self.running = False
        return advanced

    def snapshot(self):
        counts = {
            k: sum(g.status == k for g in self.games) for k in ("playing", "won", "over", "limit")
        }
        families = {}
        for family in LABELS:
            subset = [g for g in self.games if g.family == family]
            done = [g for g in subset if g.status != "playing"]
            wins = sum(g.status == "won" for g in done)
            families[family] = {
                "label": LABELS[family],
                "games": len(subset),
                "finished": len(done),
                "wins": wins,
                "win_rate": wins / len(done) if done else None,
                "mean_score": sum(g.env.score for g in subset) / len(subset) if subset else None,
            }
        return {
            "games": [g.public() for g in self.games],
            "selected": self.selected,
            "detail": self.games[self.selected].public(detail=True),
            "counts": counts,
            "families": families,
            "playing": self.running,
            "speed": self.speed,
            "mode": self.mode,
            "family": self.family,
            "record": self.record,
            "rounds": self.rounds,
            "steps": self.steps,
            "step_seconds": self.step_seconds,
            "message": self.message,
            "archive_limit": MAX_ARCHIVES,
        }
