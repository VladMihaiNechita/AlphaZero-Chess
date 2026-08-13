"""Rule and state-management tests for :mod:`chess_game.game`."""

from __future__ import annotations

import random

import chess

from chess_game.game import ChessGame


def _ucis(moves: list[chess.Move]) -> set[str]:
    """Return a move collection as a set of UCI strings."""

    return {move.uci() for move in moves}


def test_starting_position_exposes_only_legal_piece_moves() -> None:
    game = ChessGame()

    assert game.board == chess.Board()
    assert _ucis(game.legal_moves_from(chess.E2)) == {"e2e3", "e2e4"}
    assert _ucis(game.legal_moves_from(chess.B1)) == {"b1a3", "b1c3"}
    assert game.legal_moves_from(chess.E7) == []
    assert game.is_human_turn
    assert not game.is_game_over


def test_illegal_human_move_is_rejected_without_changing_board() -> None:
    game = ChessGame()
    starting_fen = game.board.fen()

    assert game.apply_human_move(chess.E2, chess.E5) is None
    assert game.apply_human_move(chess.E7, chess.E6) is None
    assert game.board.fen() == starting_fen
    assert game.last_move is None


def test_human_cannot_move_twice_and_ai_restores_human_turn() -> None:
    game = ChessGame(rng=random.Random(7))

    assert game.apply_random_move() is None
    human_move = game.apply_human_move(chess.E2, chess.E4)
    assert human_move == chess.Move.from_uci("e2e4")
    assert not game.is_human_turn

    position_after_human_move = game.board.fen()
    assert game.apply_human_move(chess.D2, chess.D4) is None
    assert game.board.fen() == position_after_human_move

    legal_ai_moves = set(game.board.legal_moves)
    ai_move = game.apply_random_move()
    assert ai_move in legal_ai_moves
    assert game.last_move == ai_move
    assert game.is_human_turn


def test_random_ai_selects_and_applies_a_legal_move() -> None:
    game = ChessGame(human_color=chess.BLACK, rng=random.Random(1234))
    legal_moves_before = set(game.board.legal_moves)

    move = game.apply_random_move()

    assert move in legal_moves_before
    assert game.last_move == move
    assert len(game.board.move_stack) == 1
    assert game.board.peek() == move
    assert game.board.turn == chess.BLACK
    assert game.is_human_turn


def test_agent_applies_an_externally_selected_legal_move() -> None:
    game = ChessGame()
    assert game.apply_human_move(chess.E2, chess.E4) is not None
    selected_move = chess.Move.from_uci("e7e5")

    applied_move = game.apply_agent_move(selected_move)

    assert applied_move is selected_move
    assert game.last_move == selected_move
    assert game.board.piece_at(chess.E5) == chess.Piece(chess.PAWN, chess.BLACK)
    assert len(game.board.move_stack) == 2
    assert game.is_human_turn


def test_agent_rejects_illegal_and_stale_moves_without_changing_board() -> None:
    game = ChessGame()
    assert game.apply_human_move(chess.E2, chess.E4) is not None

    position_before_illegal_move = game.board.fen()
    assert game.apply_agent_move(chess.Move.from_uci("e7e4")) is None
    assert game.board.fen() == position_before_illegal_move
    assert len(game.board.move_stack) == 1

    stale_move = chess.Move.from_uci("g8f6")
    assert stale_move in game.board.legal_moves
    game.board.set_fen(
        "rnbqkbnr/pppp1ppp/5p2/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2"
    )
    assert stale_move not in game.board.legal_moves
    position_before_stale_move = game.board.fen()

    assert game.apply_agent_move(stale_move) is None
    assert game.board.fen() == position_before_stale_move
    assert game.last_move is None


def test_agent_rejects_non_move_values_without_changing_board() -> None:
    game = ChessGame()
    assert game.apply_human_move(chess.E2, chess.E4) is not None
    position_before = game.board.fen()

    for invalid_move in (None, "e7e5", object()):
        assert game.apply_agent_move(invalid_move) is None  # type: ignore[arg-type]
        assert game.board.fen() == position_before
        assert len(game.board.move_stack) == 1


def test_agent_move_is_rejected_during_human_turn() -> None:
    game = ChessGame()
    legal_human_move = chess.Move.from_uci("e2e4")
    starting_fen = game.board.fen()

    assert legal_human_move in game.board.legal_moves
    assert game.apply_agent_move(legal_human_move) is None
    assert game.board.fen() == starting_fen
    assert game.last_move is None


def test_agent_move_is_rejected_in_a_terminal_position() -> None:
    game = ChessGame(human_color=chess.BLACK)
    game.board.set_fen(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )
    terminal_fen = game.board.fen()

    assert game.is_game_over
    assert not game.is_human_turn
    assert game.apply_agent_move(chess.Move.from_uci("e2e3")) is None
    assert game.board.fen() == terminal_fen
    assert game.last_move is None


def test_castling_is_available_only_when_legal() -> None:
    game = ChessGame()
    game.board.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

    king_moves = _ucis(game.legal_moves_from(chess.E1))
    assert "e1g1" in king_moves
    assert "e1c1" in king_moves

    castling_move = game.apply_human_move(chess.E1, chess.G1)
    assert castling_move == chess.Move.from_uci("e1g1")
    assert game.board.king(chess.WHITE) == chess.G1
    assert game.board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)

    # A rook on f8 attacks f1, so the white king may not cross f1 to castle.
    game.board.set_fen("r3kr1r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    king_moves = _ucis(game.legal_moves_from(chess.E1))
    assert "e1g1" not in king_moves
    assert "e1c1" in king_moves


def test_en_passant_capture_is_exposed_and_applied() -> None:
    game = ChessGame()
    game.board.set_fen("8/8/8/3pP3/8/8/8/4K2k w - d6 0 2")

    assert "e5d6" in _ucis(game.legal_moves_from(chess.E5))
    move = game.apply_human_move(chess.E5, chess.D6)

    assert move == chess.Move.from_uci("e5d6")
    assert game.board.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)
    assert game.board.piece_at(chess.D5) is None


def test_pinned_piece_cannot_expose_its_king() -> None:
    game = ChessGame()
    game.board.set_fen("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1")

    rook_moves = _ucis(game.legal_moves_from(chess.E2))

    assert "e2e3" in rook_moves
    assert "e2e8" in rook_moves
    assert "e2d2" not in rook_moves
    assert "e2f2" not in rook_moves
    assert game.apply_human_move(chess.E2, chess.D2) is None


def test_unrelated_piece_cannot_move_while_king_is_in_check() -> None:
    game = ChessGame()
    game.board.set_fen("k3r3/8/8/8/8/8/8/1N2K3 w - - 0 1")

    assert game.board.is_check()
    assert game.legal_moves_from(chess.B1) == []
    assert game.apply_human_move(chess.B1, chess.C3) is None


def test_all_promotion_choices_are_reported_and_applied() -> None:
    expected = {chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT}
    game = ChessGame()
    promotion_fen = "7k/P7/8/8/8/8/8/7K w - - 0 1"
    game.board.set_fen(promotion_fen)

    assert set(game.promotion_options(chess.A7, chess.A8)) == expected
    assert game.apply_human_move(chess.A7, chess.A8) is None
    assert game.board.fen() == promotion_fen

    for piece_type in expected:
        game = ChessGame()
        game.board.set_fen(promotion_fen)

        move = game.apply_human_move(chess.A7, chess.A8, promotion=piece_type)

        assert move == chess.Move(chess.A7, chess.A8, promotion=piece_type)
        assert game.board.piece_at(chess.A8) == chess.Piece(piece_type, chess.WHITE)
        assert game.board.piece_at(chess.A7) is None


def test_checkmate_status_game_over_guards_and_reset() -> None:
    game = ChessGame()
    game.board.set_fen(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )

    assert game.board.is_checkmate()
    assert game.is_game_over
    assert "checkmate" in game.status_text().lower()
    assert game.apply_random_move() is None
    assert game.apply_human_move(chess.A2, chess.A3) is None

    game.reset()

    assert game.board == chess.Board()
    assert game.last_move is None
    assert game.is_human_turn
    assert not game.is_game_over
