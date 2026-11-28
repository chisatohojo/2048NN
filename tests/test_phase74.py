import copy

import pytest

from learning_2048.gen2.evolution import initial_population, new_rng
from learning_2048.gen2.game import play
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.sweep import GameSlot, eligible_slot, fixed_schedule
from learning_2048.gen2.sweep_archive import SweepArchive, game_folder
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase74_train import SweepTrainer


@pytest.fixture
def plan():
    seed = 2**108 + 2000
    return {
        "evolution_seed": seed,
        "population_size": 8,
        "generation_seeds": [[seed + 1, seed + 2], [seed + 3, seed + 4]],
        "step_cap": 30,
    }


def test_independent_context_and_rng_restore_equals_sequential(plan):
    population = initial_population(4, new_rng(plan["evolution_seed"]))
    seed = plan["generation_seeds"][0][0]
    games = [GameSlot(i, p, seed, 30) for i, p in enumerate(population)]
    for _ in range(6):
        for game in games:
            game.advance()
    restored = [
        GameSlot(i, p, seed, 30, copy.deepcopy(game.checkpoint()))
        for i, (p, game) in enumerate(zip(population, games, strict=True))
    ]
    for game, old in zip(restored, games, strict=True):
        assert game.checkpoint()["spawn_rng_final"] == old.checkpoint()["spawn_rng_final"]
        while not game.done:
            game.advance()
        sequential, _ = play(game.individual, seed, 30)
        assert game.record() == sequential


def test_dispatch_skips_current_owner():
    assert fixed_schedule(3, 2) == [0, 2, 4, 1, 3, 5]
    assert eligible_slot([1, 3, 5], {0: None, 2: None}, 2) == 2
    assert eligible_slot([1, 3], {0: None, 2: None}, 2) is None


def test_snapshot_delta_has_no_repeated_boards_and_resyncs():
    live = SweepLive("synthetic", 8, 4, event_capacity=2)
    people = [{"id": "i0", "frame": None}, {"id": "i1", "frame": None}]
    live.emit("generation_started", update={"individuals": people})
    first = live.snapshot(0)
    frame = {"game_id": "x", "step": 1, "board": [0] * 16}
    live.emit("board_update", update={"active_games": [{"id": "i0", "frame": frame}]})
    changed = live.snapshot(first["sequence"])
    assert changed["boards"] == {"i0": frame}
    assert live.snapshot(changed["sequence"])["state"] is None
    for _ in range(3):
        live.emit("board_update")
    recovered = live.snapshot(first["sequence"])
    assert recovered["resync"] and recovered["full"] and recovered["boards"]["i0"] == frame
    live.request("speed:5")
    assert live.snapshot(0)["state"]["speed"] == 5


def test_safe_stop_preserves_inflight_and_finished_matches_reference(tmp_path, plan):
    ref = tmp_path / "ref"
    SweepTrainer(ref, plan, SweepLive("ref", 8, 1), lambda: None, 1, True).run()
    archive = tmp_path / "active"

    class StopInMiddle(SweepLive):
        def emit(self, event_type, **fields):
            super().emit(event_type, **fields)
            if (
                event_type == "board_update"
                and self.data["completed_games"] >= 4
                and len(self.data["active_games"]) == 4
                and self.desired is None
            ):
                self.request("stop")

    live = StopInMiddle("phase74", 8, 4)
    live.start(lambda: SweepTrainer(archive, plan, live, lambda: None, 4).run())
    live.worker.join(10)
    assert live.data["status"] == "STOPPED" and not live.data["finished"]
    shard = game_folder(archive, 0)
    before = {p.name: p.read_bytes() for p in shard.iterdir()}
    snap = pair(archive / "progress" / "00000", 0, 0)
    assert len(snap["active"]) == 4 and any(game["step_count"] for game in snap["active"])
    assert len(before) > 0
    SweepTrainer(archive, plan, SweepLive("resume", 8, 4), lambda: None, 4).run()
    assert all((shard / name).read_bytes() == data for name, data in before.items())
    assert pair(ref / "final", 0, 0) == pair(archive / "final", 0, 0)


def test_failed_progress_commit_halts_without_touching_game_pairs(tmp_path, plan, monkeypatch):
    from scripts import phase74_train as runner

    original = runner.write_exclusive

    def fail_progress(path, body):
        if path.parent.parent.name == "progress" and path.suffix == ".commit":
            raise OSError("interrupted active checkpoint")
        original(path, body)

    monkeypatch.setattr(runner, "write_exclusive", fail_progress)

    class Pause(SweepLive):
        def emit(self, event_type, **fields):
            super().emit(event_type, **fields)
            if (
                event_type == "board_update"
                and self.data["completed_games"] >= 4
                and self.desired is None
            ):
                self.request("pause")

    live = Pause("failure", 8, 4)
    live.start(lambda: SweepTrainer(tmp_path, plan, live, lambda: None, 4).run())
    live.worker.join(10)
    assert live.data["status"] == "ERROR"
    shard = game_folder(tmp_path, 0)
    before = {p: p.read_bytes() for p in shard.iterdir()}
    assert len(before) >= 8
    with pytest.raises(ValueError, match="Unpaired"):
        SweepTrainer(tmp_path, plan, SweepLive("restart", 8, 4), lambda: None, 4).run()
    assert all(p.read_bytes() == content for p, content in before.items())


def test_index_fallback_uses_immutable_sources_and_bounds_cache(tmp_path, plan):
    SweepTrainer(tmp_path, plan, SweepLive("archive", 8, 4), lambda: None, 4).run()
    archive = SweepArchive(tmp_path, plan)
    before = archive.generation(1, 2)
    damaged = tmp_path / "index" / "00001-00000.data"
    damaged.write_bytes(b"{}")
    assert archive.generation(1, 2) == before
    assert damaged.read_bytes() == b"{}"
    assert archive.catalog(2, 1, 1)["generations"][0]["generation"] == 1
    assert len(archive.cache) <= 3
    assert layout(tmp_path, "results") == [(0, 0), (1, 0)]
    game = before["individuals"][0]["games"][0]
    assert archive.game(game["id"], 2)["frames"][-1]["score"] == game["score"]
