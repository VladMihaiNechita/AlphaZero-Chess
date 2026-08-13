"""Generate AlphaZero chess self-play data for the replay buffer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from chess_game.agents import (
    AlphaZeroEvaluator,
    AlphaZeroNetwork,
    AlphaZeroNetworkConfig,
)
from chess_game.self_play import SelfPlayConfig, SelfPlayRunner
from chess_game.training import ReplayBuffer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate AlphaZero self-play data.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--simulations", type=int, default=800)
    parser.add_argument("--max-plies", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=1_000_000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="use random 2-block/32-channel weights for a pipeline smoke test",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("games", "simulations", "max_plies", "capacity"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_plies > 512:
        parser.error("--max-plies cannot exceed the paper's 512-ply cap")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if args.checkpoint is not None and args.tiny:
        parser.error("--tiny cannot be combined with --checkpoint")

    try:
        device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if args.device == "auto"
            else torch.device(args.device)
        )
    except RuntimeError as error:
        parser.error(f"invalid --device: {error}")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    torch.manual_seed(args.seed)
    if args.checkpoint is not None:
        evaluator = AlphaZeroEvaluator(checkpoint=args.checkpoint, device=device)
    else:
        config = (
            AlphaZeroNetworkConfig(channels=32, residual_blocks=2)
            if args.tiny
            else AlphaZeroNetworkConfig()
        )
        evaluator = AlphaZeroEvaluator(AlphaZeroNetwork(config), device=device)
        print("WARNING: no checkpoint supplied; self-play uses random untrained weights.")

    replay = (
        ReplayBuffer.load(args.output, capacity=args.capacity, seed=args.seed)
        if args.output.is_file()
        else ReplayBuffer(args.capacity, seed=args.seed)
    )
    runner = SelfPlayRunner(
        evaluator,
        SelfPlayConfig(
            simulations=args.simulations,
            max_plies=args.max_plies,
        ),
        seed=args.seed,
    )
    for game_number in range(1, args.games + 1):
        result = runner.play_game()
        replay.extend(result.examples)
        print(
            f"game={game_number}/{args.games} plies={result.plies} "
            f"outcome={result.outcome:+d} replay={len(replay)}"
        )
        replay.save(args.output)
    print(f"Saved replay data to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
