"""Public interfaces shared by chess move agents and evaluators."""

from __future__ import annotations

import threading
from typing import Protocol, runtime_checkable

import chess


@runtime_checkable
class MoveAgent(Protocol):
    """An object that can choose a legal move without changing the board."""

    name: str

    def choose_move(
        self,
        board: chess.Board,
        cancel_event: threading.Event | None = None,
    ) -> chess.Move | None:
        """Choose a move, or return ``None`` when the position is terminal."""


@runtime_checkable
class PolicyValueEvaluator(Protocol):
    """Estimate move priors and position value for the side to move.

    The policy need not already be normalized, but its keys should be legal
    moves and its weights should be finite and non-negative.  The value uses
    the AlphaZero convention: ``1`` is a win for the current side to move,
    ``-1`` is a loss, and ``0`` is an equal position.
    """

    def evaluate(
        self,
        board: chess.Board,
    ) -> tuple[dict[chess.Move, float], float]:
        """Return ``(policy, value)`` without modifying ``board``."""
