"""Chess rules and turn management for the desktop game.

The :class:`ChessGame` controller deliberately contains no UI code.  It wraps
``python-chess`` so callers get the complete standard chess ruleset while the
view only has to deal with selecting squares and drawing the resulting board.
"""

from __future__ import annotations

import random

import chess


class ChessGame:
    """Manage one human-versus-computer chess game.

    Args:
        human_color: The side controlled by the human (``chess.WHITE`` or
            ``chess.BLACK``).
        rng: Optional random-number generator.  Supplying a seeded
            :class:`random.Random` makes the agent's choices reproducible.

    Notes:
        ``board`` is intentionally public so a UI can inspect pieces, checks,
        and other state using the normal :mod:`chess` API.  Square arguments
        use python-chess indices: ``chess.A1 == 0`` through ``chess.H8 == 63``.
    """

    _PROMOTION_ORDER: tuple[int, ...] = (
        chess.QUEEN,
        chess.ROOK,
        chess.BISHOP,
        chess.KNIGHT,
    )

    def __init__(
        self,
        human_color: chess.Color = chess.WHITE,
        rng: random.Random | None = None,
    ) -> None:
        """Create a game in the standard starting position."""

        if human_color not in (chess.WHITE, chess.BLACK):
            raise ValueError("human_color must be chess.WHITE or chess.BLACK")

        self.human_color: chess.Color = bool(human_color)
        self._rng = rng if rng is not None else random.Random()
        self.board = chess.Board()

    def reset(self) -> None:
        """Restore the standard starting position.

        The configured human color and random-number generator are retained.
        """

        self.board = chess.Board()

    @property
    def is_human_turn(self) -> bool:
        """Whether the board's side to move is controlled by the human."""

        return self.board.turn == self.human_color

    @property
    def is_game_over(self) -> bool:
        """Whether the game has ended, including a currently claimable draw."""

        return self.board.is_game_over(claim_draw=True)

    @property
    def last_move(self) -> chess.Move | None:
        """Return the most recently played move, or ``None`` before any move."""

        return self.board.peek() if self.board.move_stack else None

    def legal_moves_from(self, square: int) -> list[chess.Move]:
        """Return every currently legal move originating at ``square``.

        An invalid square, a square belonging to the side not currently moving,
        or a terminal position produces an empty list.  Promotion moves appear
        once per legal promotion piece.
        """

        if not self._is_square(square) or self.is_game_over:
            return []

        return [
            move for move in self.board.legal_moves if move.from_square == square
        ]

    def promotion_options(
        self,
        from_square: int,
        to_square: int,
    ) -> tuple[int, ...]:
        """Return legal promotion piece types for a source/destination pair.

        Values are python-chess piece-type constants and are returned in queen,
        rook, bishop, knight order.  A non-promotion or illegal move returns an
        empty tuple.
        """

        if not self._is_square(to_square):
            return ()

        available = {
            move.promotion
            for move in self.legal_moves_from(from_square)
            if move.to_square == to_square and move.promotion is not None
        }
        return tuple(
            piece_type
            for piece_type in self._PROMOTION_ORDER
            if piece_type in available
        )

    def apply_human_move(
        self,
        from_square: int,
        to_square: int,
        promotion: int | None = None,
    ) -> chess.Move | None:
        """Apply a legal human move and return it.

        ``None`` is returned without modifying the board when it is not the
        human's turn, the position is over, the squares are invalid, or the
        requested move is illegal.  A promotion move is accepted only when its
        explicit ``promotion`` piece type is supplied.
        """

        if (
            not self.is_human_turn
            or self.is_game_over
            or not self._is_square(from_square)
            or not self._is_square(to_square)
        ):
            return None

        if promotion is not None and promotion not in self._PROMOTION_ORDER:
            return None

        move = chess.Move(from_square, to_square, promotion=promotion)
        if move not in self.board.legal_moves:
            return None

        self.board.push(move)
        return move

    def apply_agent_move(self, move: chess.Move) -> chess.Move | None:
        """Apply a move selected by the computer agent and return it.

        ``None`` is returned without modifying the board when ``move`` is not
        a :class:`chess.Move`, it is the human's turn, the position is over,
        or the move is not legal in the current position.  Validation happens
        against the live board so a move selected from stale search state is
        safely rejected.
        """

        if (
            not isinstance(move, chess.Move)
            or self.is_human_turn
            or self.is_game_over
            or move not in self.board.legal_moves
        ):
            return None

        self.board.push(move)
        return move

    def apply_random_move(self) -> chess.Move | None:
        """Choose uniformly among legal agent moves, apply one, and return it.

        ``None`` is returned without modifying the board during the human's
        turn or once the game is over.
        """

        if self.is_human_turn or self.is_game_over:
            return None

        legal_moves = list(self.board.legal_moves)
        if not legal_moves:
            return None

        move = self._rng.choice(legal_moves)
        return self.apply_agent_move(move)

    def status_text(self) -> str:
        """Return concise user-facing text describing the current position."""

        outcome = self.board.outcome(claim_draw=True)
        if outcome is not None:
            termination = outcome.termination
            if termination == chess.Termination.CHECKMATE:
                winner = "White" if outcome.winner == chess.WHITE else "Black"
                return f"Checkmate - {winner} wins!"
            if termination == chess.Termination.STALEMATE:
                return "Stalemate - draw."
            if termination == chess.Termination.INSUFFICIENT_MATERIAL:
                return "Draw - insufficient material."
            if termination == chess.Termination.SEVENTYFIVE_MOVES:
                return "Draw - seventy-five-move rule."
            if termination == chess.Termination.FIVEFOLD_REPETITION:
                return "Draw - fivefold repetition."
            if termination == chess.Termination.FIFTY_MOVES:
                return "Draw - fifty-move rule."
            if termination == chess.Termination.THREEFOLD_REPETITION:
                return "Draw - threefold repetition."

            if outcome.winner is None:
                return "Game over - draw."
            winner = "White" if outcome.winner == chess.WHITE else "Black"
            return f"Game over - {winner} wins!"

        side = "White" if self.board.turn == chess.WHITE else "Black"
        if self.board.is_check():
            return f"{side} to move - check!"
        return f"{side} to move."

    @staticmethod
    def _is_square(square: object) -> bool:
        """Return whether ``square`` is a valid python-chess square index."""

        return isinstance(square, int) and 0 <= square < 64
