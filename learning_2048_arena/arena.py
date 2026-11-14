"""Independent game states, shared immutable models, and bounded replay archives."""

import hashlib
import json
import secrets
import struct
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np

from learning_2048.env import Game2048Env
from learning_2048_phase3d.kernel import values
from learning_2048_phase3d.reward import transition
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase4.protocol import BONUSES, load, path_for
from learning_2048_phase6 import interactive
from learning_2048_phase6.model import load_checkpoint
from learning_2048_phase14 import kernel
from learning_2048_phase14.mechanics import line_tables, ranks
from learning_2048_phase61 import interactive as interactive_v2
from learning_2048_phase61.model import load_checkpoint as load_v2_checkpoint
from learning_2048_phase64.spectate import SearchPool

NAMES = ("上", "右", "下", "左")
LABELS = {
    "A": "自律 A",
    "B": "自律 B",
    "C": "固定教師 C",
    "R": "研究 C",
    "P": "研究 V1",
    "V": "研究 V2",
}
FRAME = struct.Struct("<16BIb")
MAX_STEPS = 2000
MAX_ARCHIVES = 198
MAX_HIGHLIGHTS = 16
HIGHLIGHT_FRAMES = 16
SEED_BASE = 10**15
SEED_RANGE = 10**12


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Models:
    """Index zero is a fixed rule; final-evaluation outcomes are never read."""

    def __init__(self, *, enable_phase61=False):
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
        research = Path("runs/phase6-main/model-0/C/checkpoint-002000.npz")
        if research.exists():
            weights, info = load_checkpoint(research)
            if (
                info.get("condition") != "C"
                or info.get("model_index") != 0
                or info.get("games") != 2000
                or info.get("bonus4096") != 8192
                or info.get("bonus2048") != 4096
                or info.get("training_goal") != 4096
                or info.get("alpha") != 0.1
                or info.get("max_steps") != 4000
                or info.get("next_seed") != 6_400_000_002_000
                or info.get("plan_sha256") != digest("configs/phase6-plan.json")
                or info.get("source_sha256") != self.items["B"]["model_sha256"]
            ):
                raise ValueError("研究モデルの識別情報が不正です")
            weights.flags.writeable = False
            weight_hash = hashlib.sha256(weights.tobytes()).hexdigest()
            policy = replace(
                self.items["B"]["policy"], weights=weights, source_weight_sha256=weight_hash
            )
            self.items["R"] = {
                "policy": policy,
                "file": research,
                "model_sha256": digest(research),
                "weight_sha256": weight_hash,
                "training_seed": info["next_seed"] - info["games"],
            }
        if enable_phase61:
            self.load_phase61()

    def load_phase61(self):
        source = Path("runs/phase6-main/model-0/B/checkpoint-002000.npz")
        if not source.exists():
            return
        original_weights, original_info = load_checkpoint(source)
        if (
            original_info.get("condition") != "B"
            or original_info.get("model_index") != 0
            or original_info.get("games") != 2000
            or original_info.get("bonus4096") != 0
            or original_info.get("source_sha256") != self.items["B"]["model_sha256"]
        ):
            raise ValueError("V1移行元の識別情報が不正です")
        trained_old = Path("runs/phase61-main/model-0/A/checkpoint-003000.npz")
        if trained_old.exists():
            old_weights, old_info = load_checkpoint(trained_old)
            if (
                old_info.get("condition") != "A"
                or old_info.get("model_index") != 0
                or old_info.get("games") != 3000
                or old_info.get("source_sha256") != digest(source)
                or old_info.get("plan_sha256") != digest("configs/phase61-plan.json")
                or old_info.get("migration") != "identity"
                or old_info.get("goal") != 8192
                or old_info.get("alpha") != 0.1
                or old_info.get("bonus2048") != 4096
                or old_info.get("bonus4096") != 0
                or old_info.get("max_steps") != 4000
                or old_info.get("next_seed") != 10_600_000_003_000
            ):
                raise ValueError("V1モデルの識別情報が不正です")
            self._add_phase61("P", trained_old, old_weights, old_info, "v1")
        else:
            self._add_phase61("P", source, original_weights, original_info, "v1")
        candidate = Path("runs/phase61-main/model-0/B/checkpoint-003000.npz")
        if not candidate.exists():
            return
        weights, info = load_v2_checkpoint(candidate)
        if (
            info.get("condition") != "B"
            or info.get("model_index") != 0
            or info.get("games") != 3000
            or info.get("source_sha256") != digest(source)
            or info.get("plan_sha256") != digest("configs/phase61-plan.json")
            or info.get("migration") != "radix16_each_digit_min11_v1"
            or info.get("goal") != 8192
            or info.get("alpha") != 0.1
            or info.get("bonus2048") != 4096
            or info.get("bonus4096") != 0
            or info.get("max_steps") != 4000
            or info.get("next_seed") != 10_600_000_003_000
        ):
            raise ValueError("V2モデルの識別情報が不正です")
        self._add_phase61("V", candidate, weights, info, "v2")

    def _add_phase61(self, label, path, weights, info, representation):
        weights.flags.writeable = False
        weight_hash = hashlib.sha256(weights.tobytes()).hexdigest()
        policy = replace(
            self.items["B"]["policy"], weights=weights, source_weight_sha256=weight_hash
        )
        self.items[label] = {
            "policy": policy,
            "file": path,
            "model_sha256": digest(path),
            "weight_sha256": weight_hash,
            "training_seed": info["next_seed"] - info["games"],
            "representation": representation,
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
    return FRAME.pack(*interactive.ranks(board).tolist(), int(score), int(action))


def unpack_frame(frame):
    raw = FRAME.unpack(frame)
    return {
        "board": [0 if r == 0 else 1 << r for r in raw[:16]],
        "score": raw[16],
        "action": raw[17],
    }


class Game:
    def __init__(
        self,
        index,
        family,
        seed,
        model,
        *,
        goal=2048,
        max_steps=MAX_STEPS,
        search_depth=1,
        search_pool=None,
    ):
        self.index, self.family, self.seed, self.model = index, family, seed, model
        self.goal, self.max_steps = goal, max_steps
        self.env = Game2048Env(terminate_on_win=goal == 2048)
        board, _ = self.env.reset(seed=seed)
        self.board = tuple(int(x) for x in board)
        self.ties = np.random.default_rng(seed + 2**40).random(max_steps)
        self.moves = 0
        self.status = "playing"
        self.last_direction = None
        self.frames = [pack_frame(self.board, 0, -1)]
        self.search_depth, self.search_pool = search_depth, search_pool
        self.search_future = None
        self.last_decision = None
        self.next = self.decide() if search_depth == 1 else None

    def decide(self):
        if self.model.get("representation") == "v2":
            return interactive_v2.decision(
                self.model["policy"], self.board, self.ties[self.moves], self.goal, self.env.won
            )
        if self.goal == 2048:
            return decision(self.model["policy"], self.board, self.ties[self.moves])
        return interactive.decision(
            self.model["policy"], self.board, self.ties[self.moves], self.goal, self.env.won
        )

    def step(self):
        if self.status != "playing":
            return False
        if self.search_depth in (2, 3) and self.next is None:
            if self.search_future is None:
                self.search_future = self.search_pool.submit(
                    self.model["policy"].weights,
                    self.board,
                    self.ties[self.moves],
                    self.goal,
                    self.env.won,
                    self.search_depth == 3,
                )
                return False
            if not self.search_future.done():
                return False
            self.next = self.search_future.result()
            self.search_future = None
        chosen = self.next
        if self.search_depth in (2, 3):
            self.last_decision = {**chosen, "last_played": True}
        board, _, terminated, truncated, info = self.env.step(chosen["action"])
        if not info["moved"]:
            raise RuntimeError("不正操作を検出しました")
        self.board = tuple(int(x) for x in board)
        self.moves += 1
        self.last_direction = chosen["direction"]
        self.frames.append(pack_frame(self.board, info["score"], chosen["action"]))
        achieved = self.goal != 0 and info["max_tile"] >= self.goal
        if achieved:
            self.status = "won"
        elif terminated:
            self.status = "over"
        elif truncated or self.moves >= self.max_steps:
            self.status = "limit"
        self.next = self.decide() if self.status == "playing" and self.search_depth == 1 else None
        if self.status == "playing" and self.search_depth in (2, 3):
            self.search_future = self.search_pool.submit(
                self.model["policy"].weights,
                self.board,
                self.ties[self.moves],
                self.goal,
                self.env.won,
                self.search_depth == 3,
            )
        return True

    def public(self, *, detail=False):
        if self.search_future is not None and self.search_future.done():
            self.next = self.search_future.result()
            self.search_future = None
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
            "reached_2048": self.env.won,
        }
        if detail:
            out.update(
                {
                    "decision": self.next or self.last_decision,
                    "model_sha256": self.model["model_sha256"],
                    "training_seed": self.model["training_seed"],
                    "representation": self.model.get("representation", "v1"),
                    "search_depth": self.search_depth,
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
            "goal": self.goal,
            "max_steps": self.max_steps,
            "model_sha256": self.model["model_sha256"],
            "weight_sha256": self.model["weight_sha256"],
            "training_seed": self.model["training_seed"],
            "representation": self.model.get("representation", "v1"),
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
            result[-1]["goal"] = item.get("goal", 2048)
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
        self.endless = False
        self.highlights_enabled = True
        self.highlight_queue = []
        self.active_highlight = None
        self.last_highlight_index = None
        self.dropped_highlights = 0
        self.cycle = 1
        self.completed_cycles = self.total_games = self.total_wins = 0
        self.total_2048 = self.total_4096 = self.total_8192 = self.total_16384 = 0
        self.goal, self.max_steps = 2048, MAX_STEPS
        self.search_depth, self.search_pool = 1, None
        self.manual_pending = None
        self.waiting_round = False
        self.restart(mode, family)

    def restart(
        self, mode, family, *, automatic=False, goal=None, max_steps=None, search_depth=None
    ):
        if mode not in ("challenge", "versus", "paired") or family not in self.models.items:
            raise ValueError("不明なモードまたはモデルです")
        goal = self.goal if goal is None else goal
        max_steps = self.max_steps if max_steps is None else max_steps
        search_depth = self.search_depth if search_depth is None else search_depth
        if (
            type(search_depth) is not int
            or search_depth not in (1, 2, 3)
            or (search_depth in (2, 3) and (mode != "challenge" or family != "V"))
        ):
            raise ValueError("先読みは研究V2のチャレンジモードで利用できます")
        if search_depth in (2, 3) and self.models.items[family]["policy"].inference_bonus != 4096:
            raise ValueError("先読みは2048ボーナス4096のモデルを必要とします")
        if search_depth in (2, 3) and self.search_pool is None:
            self.search_pool = SearchPool()
        if type(goal) is not int or (
            goal != 0 and (goal < 2048 or goal > 32768 or goal & (goal - 1))
        ):
            raise ValueError("目標タイルが不正です")
        if type(max_steps) is not int or not 1 <= max_steps <= 4000:
            raise ValueError("操作上限が不正です")
        self.models.verify()
        for game in self.games:
            if getattr(game, "search_future", None) is not None:
                game.search_future.cancel()
        # Paired mode intentionally shares one game seed across the three families.
        shared = (
            [self.seeds.reserve() for _ in range((self.count + 2) // 3)] if mode == "paired" else []
        )
        games = []
        for i in range(self.count):
            model_name = family if mode == "challenge" else ("A", "B", "C")[i % 3]
            seed = shared[i // 3] if mode == "paired" else self.seeds.reserve()
            games.append(
                Game(
                    i,
                    model_name,
                    seed,
                    self.models.items[model_name],
                    goal=goal,
                    max_steps=max_steps,
                    search_depth=search_depth,
                    search_pool=self.search_pool,
                )
            )
        self.mode, self.family, self.running = mode, family, automatic
        self.goal, self.max_steps = goal, max_steps
        self.search_depth, self.manual_pending = search_depth, None
        self.rounds = self.steps = 0
        self.step_seconds = 0.0
        self.selected = 0
        self.message = ""
        self.games = games
        self.waiting_round = False
        if automatic:
            self.cycle += 1
        else:
            self.cycle = 1
            self.completed_cycles = self.total_games = self.total_wins = 0
            self.total_2048 = self.total_4096 = self.total_8192 = self.total_16384 = 0
            self.highlight_queue.clear()
            self.active_highlight = None
            self.last_highlight_index = None
            self.dropped_highlights = 0

    def enqueue_highlight(self, game, milestone=0):
        if not self.highlights_enabled:
            return
        if milestone:
            event, priority = f"{milestone}到達", 2
        elif game.status == "won":
            event, priority = f"{getattr(game, 'goal', 2048)}達成", 2
        elif game.status == "over" and max(game.board) >= 1024:
            event, priority = "1024到達後の敗北", 1
        else:
            return
        item = {
            "id": uuid.uuid4().hex,
            "index": game.index,
            "family": game.family,
            "label": LABELS[game.family],
            "seed": game.seed,
            "model_sha256": game.model["model_sha256"],
            "training_seed": game.model["training_seed"],
            "representation": game.model.get("representation", "v1"),
            "goal": getattr(game, "goal", 2048),
            "event": event,
            "priority": priority,
            "status": game.status,
            "score": game.env.score,
            "moves": game.moves,
            "frames": list(game.frames[-HIGHLIGHT_FRAMES:]),
        }
        if len(self.highlight_queue) >= MAX_HIGHLIGHTS:
            lowest = min(x["priority"] for x in self.highlight_queue)
            if priority <= lowest:
                self.dropped_highlights += 1
                return
            self.highlight_queue.pop(
                next(i for i, x in enumerate(self.highlight_queue) if x["priority"] == lowest)
            )
            self.dropped_highlights += 1
        self.highlight_queue.append(item)

    def take_highlight(self):
        if not self.highlights_enabled or self.active_highlight or not self.highlight_queue:
            return
        priority = max(x["priority"] for x in self.highlight_queue)
        indices = [i for i, x in enumerate(self.highlight_queue) if x["priority"] == priority]
        index = next(
            (i for i in indices if self.highlight_queue[i]["index"] != self.last_highlight_index),
            indices[0],
        )
        self.active_highlight = self.highlight_queue.pop(index)
        self.last_highlight_index = self.active_highlight["index"]

    def complete_highlight(self, item_id):
        if self.active_highlight and self.active_highlight["id"] == item_id:
            self.active_highlight = None

    def public_highlight(self):
        if self.active_highlight is None:
            return None
        return {
            **self.active_highlight,
            "frames": [unpack_frame(f) for f in self.active_highlight["frames"]],
        }

    def advance_cycle(self):
        if self.waiting_round and self.running and self.endless:
            if self.highlights_enabled and (self.active_highlight or self.highlight_queue):
                return False
            self.restart(self.mode, self.family, automatic=True)
            return True
        return False

    def step(self, *, pending=None):
        started = time.perf_counter()
        advanced = 0
        offset = self.rounds % len(self.games) if self.search_depth in (2, 3) else 0
        for game in self.games[offset:] + self.games[:offset]:
            if pending is not None and game.index not in pending:
                continue
            before = max(game.board)
            if game.step():
                if pending is not None:
                    pending.discard(game.index)
                advanced += 1
                after = max(game.board)
                self.total_2048 += before < 2048 <= after
                self.total_4096 += before < 4096 <= after
                self.total_8192 += before < 8192 <= after
                self.total_16384 += before < 16384 <= after
                if before < 4096 <= after and game.status == "playing":
                    self.enqueue_highlight(game, milestone=4096)
                if before < 8192 <= after and game.status == "playing":
                    self.enqueue_highlight(game, milestone=8192)
                if game.status != "playing":
                    self.total_games += 1
                    self.total_wins += game.status == "won"
                    self.enqueue_highlight(game)
                    if self.record and not self.archives.save(game):
                        self.message = "履歴が上限に達したため、新しい履歴の保存を停止しました。"
        self.rounds += 1
        self.steps += advanced
        self.step_seconds += time.perf_counter() - started
        if not self.waiting_round and not any(g.status == "playing" for g in self.games):
            self.waiting_round = True
            self.completed_cycles += 1
            if not self.endless:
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
            "endless": self.endless,
            "cycle": self.cycle,
            "completed_cycles": self.completed_cycles,
            "total_games": self.total_games,
            "total_wins": self.total_wins,
            "waiting_round": self.waiting_round,
            "highlights_enabled": self.highlights_enabled,
            "highlight_queued": len(self.highlight_queue),
            "highlight_dropped": self.dropped_highlights,
            "highlight": self.public_highlight(),
            "goal": self.goal,
            "search_depth": self.search_depth,
            "max_steps": self.max_steps,
            "total_2048": self.total_2048,
            "total_4096": self.total_4096,
            "total_8192": self.total_8192,
            "total_16384": self.total_16384,
            "available_models": list(self.models.items),
        }
