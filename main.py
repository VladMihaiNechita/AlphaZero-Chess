"""Launch the desktop chess game against neural-guided AlphaZero MCTS."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import tkinter as tk

import torch

from chess_game.agents import (
    AlphaZeroEvaluator,
    AlphaZeroNetwork,
    MCTSAgent,
    SearchConfig,
)
from chess_game.ui import ChessApp


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "latest.pt"


def _positive_int(value: str) -> int:
    """Argparse converter for strictly positive integer options."""

    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface without creating a Tk window."""

    parser = argparse.ArgumentParser(
        description="Play chess against neural-guided AlphaZero MCTS.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "trained network checkpoint (default: checkpoints/latest.pt when "
            "that file exists; otherwise use visibly labelled random weights)"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="PyTorch inference device (default: auto)",
    )
    parser.add_argument(
        "--simulations",
        type=_positive_int,
        default=800,
        help="MCTS simulations per computer move (default: 800)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="seed network initialization and stochastic search choices",
    )
    return parser


def _select_checkpoint(requested: Path | None) -> Path | None:
    """Return an explicit checkpoint or the conventional one when present."""

    if requested is not None:
        return requested
    return DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.is_file() else None


def build_agent(args: argparse.Namespace) -> MCTSAgent:
    """Construct the requested neural evaluator and its MCTS controller."""

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = None if args.device == "auto" else args.device
    checkpoint = _select_checkpoint(args.checkpoint)
    if checkpoint is None:
        evaluator = AlphaZeroEvaluator(
            model=AlphaZeroNetwork(),
            device=device,
        )
    else:
        evaluator = AlphaZeroEvaluator(
            checkpoint=checkpoint,
            device=device,
        )

    agent = MCTSAgent(
        config=SearchConfig(simulations=args.simulations),
        evaluator=evaluator,
        seed=args.seed,
    )
    if evaluator.is_trained:
        agent.name = "AlphaZero MCTS (trained)"
    else:
        agent.name = "AlphaZero MCTS (UNTRAINED)"
    return agent


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is not available")

    agent = build_agent(args)
    root = tk.Tk()
    ChessApp(root, agent=agent)
    root.mainloop()


if __name__ == "__main__":
    main()
