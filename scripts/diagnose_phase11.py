"""Read-only audit of the retained Phase 1 model/replay; writes only a new diagnostic run."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from learning_2048.training.checkpoint import inspect_checkpoint, load_checkpoint
from learning_2048.training.observation import decode_board
from learning_2048.training.runtime import configure_cpu, write_json
from learning_2048_phase11.diagnostics import SB3Policy, distribution, rollout
from learning_2048_phase11.legal import observation_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/phase11-diagnostic"))
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    inventory = {
        path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for run in Path("runs").glob("phase1-*")
        for path in run.rglob("*")
        if path.is_file()
    }
    write_json(output / "phase1-inventory.json", inventory)
    configure_cpu(2)
    pointer = Path("runs/phase1-initial-resumed/best.json")
    checkpoint, _, _ = inspect_checkpoint(pointer)
    model, config, _ = load_checkpoint(pointer)
    result = rollout(SB3Policy(model), config, list(range(100)), trace_path=output / "steps.jsonl")
    write_json(output / "historical.json", result)
    with (checkpoint / "replay.pkl").open("rb") as handle:
        replay = pickle.load(handle)
    size = replay.buffer_size if replay.full else replay.pos
    invalid = 0
    for index in range(size):
        obs = replay.observations[index, 0]
        decode_board(obs)
        decode_board(replay.next_observations[index, 0])
        invalid += not observation_mask(obs)[int(replay.actions[index, 0, 0])]
    rng = np.random.default_rng(123)
    indices = rng.choice(size, min(2048, size), replace=False)
    obs = torch.as_tensor(replay.observations[indices, 0])
    next_obs = torch.as_tensor(replay.next_observations[indices, 0])
    actions = torch.as_tensor(replay.actions[indices, 0], dtype=torch.int64)
    reward = torch.as_tensor(replay.rewards[indices, 0])
    done = torch.as_tensor(replay.dones[indices, 0] * (1 - replay.timeouts[indices, 0]))
    with torch.no_grad():
        q = model.q_net(obs).gather(1, actions).squeeze(1)
        target = reward + (1 - done) * config.gamma * model.q_net_target(next_obs).max(1).values
        residual = target - q
        huber = torch.nn.functional.smooth_l1_loss(q, target).item()
    history = []
    for run in ("phase1-initial", "phase1-initial-resumed"):
        for line in (Path("runs") / run / "validation.jsonl").read_text().splitlines():
            record = json.loads(line)
            history.append(
                {
                    key: record[key]
                    for key in ("timesteps", "train_loss", "exploration_rate", "gradient_updates")
                }
            )
    audit = {
        "replay_size": size,
        "invalid_actions": int(invalid),
        "invalid_fraction": invalid / size,
        "terminated_transitions": int(np.sum(replay.dones[:size] * (1 - replay.timeouts[:size]))),
        "timeout_transitions": int(np.sum(replay.timeouts[:size])),
        "reward": distribution(replay.rewards[:size].ravel()),
        "sample_td_residual": distribution(residual.numpy()),
        "sample_huber_loss": huber,
        "loss_history": history,
        "model_timestep": model.num_timesteps,
        "target_diff_l2": float(
            sum(
                (a - b).square().sum()
                for a, b in zip(
                    model.q_net.parameters(), model.q_net_target.parameters(), strict=True
                )
            )
            .sqrt()
            .detach()
        ),
    }
    write_json(output / "audit.json", audit)
    print(json.dumps({"historical": result["summary"], "audit": audit}, indent=2))


if __name__ == "__main__":
    main()
