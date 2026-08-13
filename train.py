"""Train the AlphaZero chess policy/value network from a replay file."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import torch

from chess_game.agents.network import AlphaZeroNetwork, AlphaZeroNetworkConfig
from chess_game.training import AlphaZeroTrainer, ReplayBuffer, TrainerConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the AlphaZero policy/value network from versioned self-play "
            "examples. DeepMind's 44-million-game, 5,000-actor data pipeline "
            "is not reproduced by this local CLI."
        )
    )
    parser.add_argument(
        "--replay",
        type=Path,
        required=True,
        help="ReplayBuffer file produced by chess_game.training.ReplayBuffer.save().",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("alphazero_chess.pt"),
        help="Destination model checkpoint (default: alphazero_chess.pt).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume weights and global step from a trainer checkpoint.",
    )
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Use a 2-block, 32-channel model for local smoke tests.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="Optimizer updates to run in this invocation (default: 1).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=700_000,
        help="Overall training-step cap (paper default: 700000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4_096,
        help="Positions per update (paper default: 4096).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device, or 'auto' to prefer CUDA (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="Print metrics every N updates.",
    )
    return parser


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.log_every <= 0:
        parser.error("--log-every must be positive")
    if not args.replay.is_file():
        parser.error(f"replay file does not exist: {args.replay}")
    if args.resume is not None and not args.resume.is_file():
        parser.error(f"resume checkpoint does not exist: {args.resume}")
    if args.resume is not None and args.tiny:
        parser.error("--tiny cannot be combined with --resume; architecture is in checkpoint")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    replay = ReplayBuffer.load(args.replay, seed=args.seed)
    if len(replay) == 0:
        parser.error(
            "replay buffer contains no training examples; generate self-play "
            "positions before training"
        )
    if len(replay) < args.batch_size:
        parser.error(
            f"replay buffer contains {len(replay)} examples but batch size is "
            f"{args.batch_size}; choose --batch-size <= {len(replay)}"
        )

    config = TrainerConfig(batch_size=args.batch_size, max_steps=args.max_steps)
    device = _resolve_device(args.device)
    if args.resume is None:
        network_config = (
            AlphaZeroNetworkConfig(channels=32, residual_blocks=2)
            if args.tiny
            else AlphaZeroNetworkConfig()
        )
        trainer = AlphaZeroTrainer(
            AlphaZeroNetwork(network_config),
            config,
            device=device,
        )
    else:
        trainer, _ = AlphaZeroTrainer.load_checkpoint(
            args.resume,
            device=device,
            config=config,
        )

    remaining = trainer.config.max_steps - trainer.global_step
    updates = min(args.steps, remaining)
    if updates <= 0:
        parser.error(
            f"checkpoint is already at max_steps={trainer.config.max_steps}"
        )

    print(
        f"Training on {device} with {len(replay)} replay positions; "
        f"starting step {trainer.global_step}, running {updates} update(s)."
    )
    for local_step in range(1, updates + 1):
        result = trainer.train_step(replay)
        if local_step % args.log_every == 0 or local_step == updates:
            print(
                f"step={result.step} lr={result.learning_rate:.6g} "
                f"total={result.total:.6f} policy={result.policy:.6f} "
                f"value={result.value:.6f} l2={result.l2:.6f}"
            )

    trainer.save_checkpoint(
        args.output,
        metadata={
            "replay_path": str(args.replay),
            "replay_positions": len(replay),
        },
    )
    print(f"Saved checkpoint to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
