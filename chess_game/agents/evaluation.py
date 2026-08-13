"""A lightweight chess policy/value heuristic for MCTS leaf evaluation."""

from __future__ import annotations

import math

import chess


_MATERIAL: dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

_ACTIVITY_WEIGHT: dict[int, float] = {
    chess.PAWN: 0.008,
    chess.KNIGHT: 0.024,
    chess.BISHOP: 0.018,
    chess.ROOK: 0.012,
    chess.QUEEN: 0.006,
    chess.KING: 0.004,
}


def _terminal_value(board: chess.Board) -> float | None:
    """Return an exact side-to-move result, or ``None`` if play continues."""

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == board.turn else -1.0


def _center_score(square: chess.Square) -> float:
    """Return a smooth 0..1 centrality score for a square."""

    file_distance = abs(chess.square_file(square) - 3.5)
    rank_distance = abs(chess.square_rank(square) - 3.5)
    return (7.0 - file_distance - rank_distance) / 6.0


class HeuristicEvaluator:
    """Fast, deterministic policy and value estimates with no model files.

    This is deliberately modest rather than pretending to be a neural net.
    Its policy supplies useful tactical priors to PUCT, while its value blends
    material, development, pawn advancement, activity, king safety, mobility,
    and check state.  Color-dependent terms are accumulated as a White-minus-
    Black score and finally converted to the current player's perspective.
    """

    def evaluate(
        self,
        board: chess.Board,
    ) -> tuple[dict[chess.Move, float], float]:
        """Evaluate ``board`` without modifying it."""

        terminal = _terminal_value(board)
        if terminal is not None:
            return {}, terminal

        policy = self._policy(board)
        value = self._value(board)
        return policy, value

    def _policy(self, board: chess.Board) -> dict[chess.Move, float]:
        """Build normalized priors emphasizing forcing and active moves."""

        weighted_moves: list[tuple[chess.Move, float]] = []
        for move in board.legal_moves:
            moving_piece = board.piece_at(move.from_square)
            weight = 1.0 + 0.35 * _center_score(move.to_square)

            if board.is_capture(move):
                captured_piece = board.piece_at(move.to_square)
                # En-passant has an empty destination square.
                victim_value = (
                    _MATERIAL[chess.PAWN]
                    if captured_piece is None
                    else _MATERIAL[captured_piece.piece_type]
                )
                attacker_value = (
                    _MATERIAL[moving_piece.piece_type]
                    if moving_piece is not None
                    else 1.0
                )
                weight += 1.3 + 1.15 * victim_value
                weight += max(0.0, 0.16 * (victim_value - attacker_value))

            if move.promotion is not None:
                weight += 2.0 + 1.15 * _MATERIAL[move.promotion]

            if board.gives_check(move):
                weight += 2.4

            if board.is_castling(move):
                weight += 1.7

            if moving_piece is not None and moving_piece.piece_type == chess.PAWN:
                destination_rank = chess.square_rank(move.to_square)
                progress = (
                    destination_rank
                    if moving_piece.color == chess.WHITE
                    else 7 - destination_rank
                )
                weight += 0.04 * max(0, progress - 1)

            weighted_moves.append((move, weight))

        total = math.fsum(weight for _, weight in weighted_moves)
        if total <= 0.0:
            return {}
        return {move: weight / total for move, weight in weighted_moves}

    def _value(self, board: chess.Board) -> float:
        """Return a bounded positional score from the side-to-move view."""

        white_score = 0.0
        bishop_counts = {chess.WHITE: 0, chess.BLACK: 0}
        pawn_files: dict[chess.Color, list[int]] = {
            chess.WHITE: [0] * 8,
            chess.BLACK: [0] * 8,
        }

        for square, piece in board.piece_map().items():
            sign = 1.0 if piece.color == chess.WHITE else -1.0
            piece_type = piece.piece_type
            white_score += sign * _MATERIAL[piece_type]

            centrality = _center_score(square)
            if piece_type == chess.PAWN:
                rank = chess.square_rank(square)
                progress = rank if piece.color == chess.WHITE else 7 - rank
                white_score += sign * (
                    0.055 * max(0, progress - 1) + 0.035 * centrality
                )
                pawn_files[piece.color][chess.square_file(square)] += 1
            elif piece_type == chess.KNIGHT:
                white_score += sign * 0.24 * centrality
            elif piece_type == chess.BISHOP:
                bishop_counts[piece.color] += 1
                white_score += sign * 0.15 * centrality
            elif piece_type == chess.ROOK:
                relative_rank = (
                    chess.square_rank(square)
                    if piece.color == chess.WHITE
                    else 7 - chess.square_rank(square)
                )
                white_score += sign * (0.06 * centrality)
                if relative_rank == 6:
                    white_score += sign * 0.12
            elif piece_type == chess.QUEEN:
                white_score += sign * 0.05 * centrality

            useful_attacks = sum(
                1
                for target in board.attacks(square)
                if board.color_at(target) != piece.color
            )
            white_score += sign * _ACTIVITY_WEIGHT[piece_type] * useful_attacks

        if bishop_counts[chess.WHITE] >= 2:
            white_score += 0.24
        if bishop_counts[chess.BLACK] >= 2:
            white_score -= 0.24

        # Doubled pawns reduce both mobility and their prospects of promoting.
        for color in chess.COLORS:
            sign = 1.0 if color == chess.WHITE else -1.0
            doubled = sum(max(0, count - 1) for count in pawn_files[color])
            white_score -= sign * 0.14 * doubled

        white_score += self._king_safety(board, chess.WHITE)
        white_score -= self._king_safety(board, chess.BLACK)

        if board.is_check():
            white_score += -0.48 if board.turn == chess.WHITE else 0.48

        # A very small initiative term prevents perfectly flat non-terminal
        # positions while remaining symmetric with respect to side to move.
        white_score += 0.025 if board.turn == chess.WHITE else -0.025

        current_player_score = (
            white_score if board.turn == chess.WHITE else -white_score
        )
        return math.tanh(current_player_score / 6.0)

    @staticmethod
    def _king_safety(board: chess.Board, color: chess.Color) -> float:
        """Estimate pawn cover, local danger, and retained castling options."""

        king_square = board.king(color)
        if king_square is None:
            return 0.0

        score = 0.0
        if board.has_kingside_castling_rights(color):
            score += 0.08
        if board.has_queenside_castling_rights(color):
            score += 0.05

        king_file = chess.square_file(king_square)
        king_rank = chess.square_rank(king_square)
        forward = 1 if color == chess.WHITE else -1
        shield_rank = king_rank + forward
        if 0 <= shield_rank < 8:
            for file_index in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
                shield_piece = board.piece_at(chess.square(file_index, shield_rank))
                if shield_piece == chess.Piece(chess.PAWN, color):
                    score += 0.075

        enemy = not color
        danger = sum(
            1
            for square in chess.SquareSet(chess.BB_KING_ATTACKS[king_square])
            if board.is_attacked_by(enemy, square)
        )
        score -= 0.065 * danger
        return score
