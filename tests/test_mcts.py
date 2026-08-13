"""Tests for the AlphaZero-inspired policy/value MCTS agent."""

from __future__ import annotations

import math
import threading

import chess
import pytest

from chess_game.agents import (
    HeuristicEvaluator,
    MCTSAgent,
    RootChildStats,
    SearchConfig,
    SearchStats,
)


def test_search_defaults_match_alphazero_chess() -> None:
    config = SearchConfig()

    assert config.simulations == 800
    assert config.c_base == 19_652.0
    assert config.c_init == 1.25
    assert config.root_dirichlet_alpha == 0.3
    assert config.root_noise_fraction == 0.0


def test_exploration_rate_uses_the_dynamic_alphazero_schedule() -> None:
    config = SearchConfig(c_base=100.0, c_init=1.5)

    assert math.isclose(config.exploration_rate(0), math.log(101 / 100) + 1.5)
    assert math.isclose(
        config.exploration_rate(99),
        math.log(200 / 100) + 1.5,
    )
    assert config.exploration_rate(99) > config.exploration_rate(0)


def test_heuristic_evaluator_returns_legal_normalized_policy() -> None:
    board = chess.Board()
    starting_fen = board.fen()

    policy, value = HeuristicEvaluator().evaluate(board)

    assert set(policy) == set(board.legal_moves)
    assert all(math.isfinite(prior) and prior > 0.0 for prior in policy.values())
    assert math.isclose(sum(policy.values()), 1.0, abs_tol=1e-12)
    assert -1.0 <= value <= 1.0
    assert board.fen() == starting_fen
    assert not board.move_stack


def test_heuristic_value_uses_the_current_players_perspective() -> None:
    white_to_move = chess.Board("4k3/8/8/8/8/8/Q7/4K3 w - - 0 1")
    black_to_move = chess.Board("4k3/8/8/8/8/8/Q7/4K3 b - - 0 1")
    evaluator = HeuristicEvaluator()

    white_value = evaluator.evaluate(white_to_move)[1]
    black_value = evaluator.evaluate(black_to_move)[1]

    assert white_value > 0.8
    assert black_value < -0.8


def test_mcts_returns_a_legal_move_without_mutating_the_input_board() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    original_fen = board.fen()
    original_stack = list(board.move_stack)
    agent = MCTSAgent(SearchConfig(simulations=80), seed=7)

    move = agent.choose_move(board)

    assert move in board.legal_moves
    assert board.fen() == original_fen
    assert board.move_stack == original_stack
    assert agent.last_stats.selected_move == move
    assert agent.last_stats.simulations == 80
    assert sum(child.visits for child in agent.last_stats.children) == 80
    assert math.isclose(
        sum(child.prior for child in agent.last_stats.children),
        1.0,
        abs_tol=1e-12,
    )
    visit_policy = agent.root_policy()
    assert set(visit_policy) == set(board.legal_moves)
    assert math.isclose(sum(visit_policy.values()), 1.0, abs_tol=1e-12)
    assert all(probability >= 0.0 for probability in visit_policy.values())
    greedy_policy = agent.last_stats.visit_policy(temperature=0.0)
    assert greedy_policy[move] == 1.0
    assert sum(probability == 1.0 for probability in greedy_policy.values()) == 1


def test_mcts_finds_a_forced_mate_in_one() -> None:
    # Qd8 is the only mate in one; the alternatives let Black continue.
    board = chess.Board("6k1/5ppp/8/8/8/3Q4/8/6K1 w - - 0 1")
    agent = MCTSAgent(SearchConfig(simulations=40), seed=1)

    move = agent.choose_move(board)

    assert move == chess.Move.from_uci("d3d8")
    board.push(move)
    assert board.is_checkmate()


def test_zero_temperature_move_selection_is_deterministic() -> None:
    board = chess.Board()
    config = SearchConfig(simulations=50, temperature=0.0)
    first_agent = MCTSAgent(config, seed=1)
    second_agent = MCTSAgent(config, seed=999)

    first_move = first_agent.choose_move(board)
    second_move = second_agent.choose_move(board)

    assert first_move == second_move
    assert first_agent.root_policy(temperature=0.0) == (
        second_agent.root_policy(temperature=0.0)
    )


def test_mcts_returns_none_for_a_terminal_position() -> None:
    board = chess.Board(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )
    agent = MCTSAgent(SearchConfig(simulations=20))

    assert agent.choose_move(board) is None
    assert agent.last_stats.simulations == 0
    assert agent.last_stats.selected_move is None
    assert agent.last_stats.root_value == -1.0


def test_pre_cancelled_search_returns_a_legal_policy_fallback_promptly() -> None:
    board = chess.Board()
    cancelled = threading.Event()
    cancelled.set()
    agent = MCTSAgent(SearchConfig(simulations=5_000), seed=3)

    move = agent.choose_move(board, cancelled)

    assert move in board.legal_moves
    assert agent.last_stats.simulations == 0
    assert agent.last_stats.selected_move == move
    policy = agent.root_policy()
    assert set(policy) == set(board.legal_moves)
    assert math.isclose(sum(policy.values()), 1.0, abs_tol=1e-12)


def test_zero_visit_policy_uses_normalized_priors() -> None:
    move_a = chess.Move.from_uci("e2e4")
    move_b = chess.Move.from_uci("d2d4")
    stats = SearchStats(
        simulations_completed=0,
        elapsed_seconds=0.0,
        root_value=0.0,
        selected_move=move_a,
        root_children=(
            RootChildStats(move_a, 0.7, 0, 0.0, 0.0),
            RootChildStats(move_b, 0.3, 0, 0.0, 0.0),
        ),
    )

    assert stats.visit_policy() == pytest.approx({move_a: 0.7, move_b: 0.3})
    assert stats.visit_policy(temperature=0.0) == {move_a: 1.0, move_b: 0.0}


def test_self_play_root_noise_remains_normalized() -> None:
    board = chess.Board()
    agent = MCTSAgent(
        SearchConfig(simulations=10, root_noise_fraction=0.25),
        seed=123,
    )

    agent.choose_move(board)

    assert math.isclose(
        sum(child.prior for child in agent.last_stats.children),
        1.0,
        abs_tol=1e-12,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"simulations": 0},
        {"simulations": True},
        {"c_base": 0.0},
        {"c_base": math.inf},
        {"c_init": 0.0},
        {"c_puct": 0.0},
        {"temperature": -0.01},
        {"root_dirichlet_alpha": 0.0},
        {"root_noise_fraction": 1.01},
        {"policy_temperature": 0.0},
        {"c_puct": math.inf},
    ],
)
def test_search_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)  # type: ignore[arg-type]
