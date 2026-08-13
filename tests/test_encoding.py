"""Tests for AlphaZero's chess state and action representations."""

from __future__ import annotations

import random

import chess
import torch

from chess_game.agents import (
    ACTION_SIZE,
    INPUT_PLANES,
    decode_move,
    encode_board,
    encode_move,
    flatten_policy_logits,
    legal_move_indices,
    legal_move_mask,
    move_probabilities_to_tensor,
    policy_logits_to_move_probabilities,
)


def test_initial_position_has_paper_shape_and_expected_planes() -> None:
    board = chess.Board()
    encoded = encode_board(board)

    assert encoded.shape == (INPUT_PLANES, 8, 8)
    assert encoded.dtype == torch.float32
    assert encoded[:12].sum().item() == 32
    assert encoded[0, 1].sum().item() == 8  # P1 pawns.
    assert encoded[6, 6].sum().item() == 8  # P2 pawns.
    assert encoded[5, 0, 4].item() == 1  # P1 king on e1.
    assert encoded[11, 7, 4].item() == 1  # P2 king on e8.
    assert encoded[14:112].count_nonzero().item() == 0

    # Colour, fullmove, P1 K/Q, P2 K/Q, halfmove-clock constant planes.
    expected_constants = (1, 1, 1, 1, 1, 1, 0)
    for offset, value in enumerate(expected_constants):
        plane = encoded[112 + offset]
        assert torch.all(plane == value)


def test_black_to_move_is_rotated_to_the_current_player_perspective() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    encoded = encode_board(board)

    # Black's a7 pawn rotates onto h2 in canonical P1 coordinates.
    assert encoded[0, 1, 7].item() == 1
    # White's e4 pawn rotates onto d5 as an opponent pawn.
    assert encoded[6, 4, 3].item() == 1
    assert torch.all(encoded[112] == 0)  # Absolute colour remains available.
    # Current frame and the reconstructed initial-position frame are present.
    assert encoded[:12].sum().item() == 32
    assert encoded[14:26].sum().item() == 32


def test_every_legal_move_round_trips_in_varied_positions() -> None:
    rng = random.Random(42)
    boards = [
        chess.Board(),
        chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
        chess.Board("8/8/8/3pP3/8/8/8/4K2k w - d6 0 2"),
        chess.Board("7k/P7/8/8/8/8/7p/7K w - - 0 1"),
        chess.Board("7k/P7/8/8/8/8/7p/7K b - - 0 1"),
    ]
    random_game = chess.Board()
    for _ in range(50):
        if random_game.is_game_over(claim_draw=True):
            break
        random_game.push(rng.choice(list(random_game.legal_moves)))
        boards.append(random_game.copy(stack=True))

    for board in boards:
        indices = legal_move_indices(board)
        assert len(indices) == len(set(indices)) == board.legal_moves.count()
        for move in board.legal_moves:
            assert decode_move(board, encode_move(board, move)) == move


def test_mask_and_policy_helpers_only_expose_legal_moves() -> None:
    board = chess.Board()
    mask = legal_move_mask(board)

    assert mask.shape == (ACTION_SIZE,)
    assert mask.dtype == torch.bool
    assert mask.sum().item() == 20

    logits = torch.linspace(-1.0, 1.0, ACTION_SIZE)
    probabilities = policy_logits_to_move_probabilities(board, logits)
    assert set(probabilities) == set(board.legal_moves)
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6
    assert all(value >= 0.0 for value in probabilities.values())

    dense = move_probabilities_to_tensor(board, probabilities)
    assert dense.shape == (ACTION_SIZE,)
    assert torch.count_nonzero(dense).item() == 20
    for move, probability in probabilities.items():
        assert abs(dense[encode_move(board, move)].item() - probability) < 1e-8


def test_convolution_policy_layout_flattens_to_source_major_indices() -> None:
    convolution_layout = torch.arange(ACTION_SIZE).reshape(73, 8, 8)
    flattened = flatten_policy_logits(convolution_layout)

    for source_rank, source_file, plane in ((0, 0, 0), (1, 4, 1), (7, 7, 72)):
        action = ((source_rank * 8 + source_file) * 73) + plane
        assert flattened[action] == convolution_layout[plane, source_rank, source_file]
