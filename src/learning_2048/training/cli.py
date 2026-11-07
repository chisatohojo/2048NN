"""CPU DQN training, checkpoint resume and inference-only evaluation commands."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from learning_2048.training.checkpoint import inspect_checkpoint, load_checkpoint
from learning_2048.training.config import TrainConfig
from learning_2048.training.evaluation import evaluate_policy
from learning_2048.training.runner import train_run
from learning_2048.training.runtime import configure_cpu, provenance, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--stop-at", type=int)
    resume = commands.add_parser("resume")
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--output", type=Path, required=True)
    resume.add_argument("--stop-at", type=int)
    resume.add_argument(
        "--total-timesteps",
        type=int,
        help="Optionally extend the planned horizon; exploration timing will change",
    )
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", type=Path)
    evaluate.add_argument("--random", action="store_true")
    evaluate.add_argument("--config", type=Path)
    evaluate.add_argument("--split", choices=("validation", "final"), default="validation")
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train_run(TrainConfig.load(args.config), args.output, stop_at=args.stop_at)
    elif args.command == "resume":
        _, _, config = inspect_checkpoint(args.checkpoint)
        if args.total_timesteps is not None:
            config = replace(config, total_timesteps=args.total_timesteps)
        train_run(config, args.output, resume=args.checkpoint, stop_at=args.stop_at)
    else:
        if args.output.exists():
            parser.error("Output exists; choose a new name")
        if args.random:
            if args.checkpoint or not args.config:
                parser.error("--random requires --config and excludes --checkpoint")
            config, model = TrainConfig.load(args.config), None
            configure_cpu(config.torch_threads)
        else:
            if not args.checkpoint or args.config:
                parser.error("DQN evaluation requires --checkpoint and uses its saved config")
            _, _, config = inspect_checkpoint(args.checkpoint)
            configure_cpu(config.torch_threads)
            model, _, _ = load_checkpoint(args.checkpoint)
        result = evaluate_policy(model, config, split=args.split)
        result["runtime"] = provenance()
        result["checkpoint"] = str(args.checkpoint) if args.checkpoint else None
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
