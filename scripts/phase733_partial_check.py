"""Additional partial-stop/TD compatibility check on a separated technical seed."""
# ruff: noqa: E501

import copy

import numpy as np

from learning_2048.afterstate.game import Game
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase720_config import read
from scripts.phase723_learning import indices, search
from scripts.phase733_experiment import learner, parents, restored, tape_record, verify_tape
from scripts.phase733_guard import ROOT, RUN


def main():
    first, origin = learner(parents()[0])
    second, _ = learner(parents()[0])
    seed = read(ROOT / "registration.json")["blocks"]["0"]["technical"] + 50
    game = Game(seed, 12000)
    initial = copy.deepcopy(game.rng.bit_generator.state)
    ch = candidates(game.board)
    action = first.act(ch)
    after, post = game.apply(action, ch)
    assert not game.done
    original = first.online.weight.detach().numpy().copy()
    target = float(search(post, original, True, 1)[0].max())
    a = first.observe(after, game.board)
    b = second.observe(after, game.board)
    assert a == b and first.raw() == second.raw() and a["target"] == target
    expected = original.copy()
    for p, index in enumerate(indices(after[None])[0]):
        expected[p, index] = expected[p, index] + 0.1 * (a["target"] - a["value"]) / 17
    assert np.array_equal(expected, first.online.weight.detach().numpy())
    assert (
        first.steps - origin["learner"]["steps"]
        == first.updates - origin["learner"]["updates"]
        == 1
    )
    snapshot = game.snapshot()
    assert restored(snapshot).snapshot() == snapshot
    record = {
        "id": "technical-budget-stop",
        "game": tape_record(game, "technical-budget-stop", 0),
        "initial_environment_rng": initial,
    }
    assert record["game"]["end_reason"] == "transition_budget"
    verify_tape(record)
    assert first.steps - origin["learner"]["steps"] == 1
    Store(RUN / "technical-partial").save(0, 0, record)
    write_json(
        ROOT / "technical-partial-audit.json",
        {
            "passed": True,
            "actual_budget_truncation": True,
            "natural_terminal": False,
            "real_technical_transitions": 1,
            "comparison_updates": 2,
            "no_fake_terminal_update": True,
            "exact_one_step_limit": True,
            "same_targets_and_float32_updates": True,
            "initial_game_and_state_restoration_exact": True,
            "clarification": "Original high-state technical trajectory ended naturally at12 operations; its resume check remains valid. Actual partial-budget replay is separately verified here.",
        },
    )


if __name__ == "__main__":
    main()
