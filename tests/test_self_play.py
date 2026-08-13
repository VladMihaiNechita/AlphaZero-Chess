"""Tests for paper-configured AlphaZero self-play generation."""

from __future__ import annotations

import threading

import chess
import torch

from chess_game.agents import HeuristicEvaluator
from chess_game.self_play import SelfPlayConfig, SelfPlayRunner


class _UniformEvaluator:
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        moves = list(board.legal_moves)
        return ({move: 1 / len(moves) for move in moves}, 0.0) if moves else ({}, 0.0)


def test_self_play_defaults_match_published_chess_configuration() -> None:
    config = SelfPlayConfig()

    assert config.simulations == 800
    assert config.sampling_plies == 30
    assert config.max_plies == 512
    assert config.c_base == 19_652.0
    assert config.c_init == 1.25
    assert config.root_dirichlet_alpha == 0.3
    assert config.root_noise_fraction == 0.25


def test_tiny_capped_self_play_game_produces_draw_targets() -> None:
    runner = SelfPlayRunner(
        HeuristicEvaluator(),
        SelfPlayConfig(simulations=2, sampling_plies=1, max_plies=4),
        seed=9,
    )

    result = runner.play_game()

    assert not result.cancelled
    assert result.outcome == 0
    assert result.plies == result.move_count == 4
    assert len(result.examples) == 4
    assert all(example.value == 0.0 for example in result.examples)
    assert all(abs(example.policy.sum().item() - 1.0) < 1e-6 for example in result.examples)
    board = chess.Board()
    for move in result.moves:
        assert move in board.legal_moves
        board.push(move)


def test_pre_cancelled_self_play_discards_unlabelled_examples() -> None:
    cancelled = threading.Event()
    cancelled.set()
    runner = SelfPlayRunner(
        HeuristicEvaluator(),
        SelfPlayConfig(simulations=2, max_plies=4),
    )

    result = runner.play_game(cancelled)

    assert result.cancelled
    assert result.examples == ()
    assert result.moves == ()
    assert result.outcome is None


def test_greedy_phase_still_stores_the_full_visit_policy_target() -> None:
    runner = SelfPlayRunner(
        _UniformEvaluator(),
        SelfPlayConfig(
            simulations=40,
            sampling_plies=0,
            max_plies=1,
            root_noise_fraction=0.0,
        ),
        seed=2,
    )

    result = runner.play_game()

    assert result.plies == 1
    assert len(result.examples) == 1
    # The played move is greedy after ply zero, but DeepMind's pseudocode
    # stores N(s,a)/sum(N), not a one-hot action target.
    assert torch.count_nonzero(result.examples[0].policy).item() > 1
