"""Tests for AlphaZero replay data, loss, and local training utilities."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest
import torch

from chess_game.agents import (
    ACTION_SIZE,
    AlphaZeroNetwork,
    AlphaZeroNetworkConfig,
)
from chess_game.training import (
    AlphaZeroTrainer,
    ReplayBuffer,
    TrainerConfig,
    TrainingExample,
    alpha_zero_loss,
    training_examples_from_game,
)


TINY_CONFIG = AlphaZeroNetworkConfig(channels=4, residual_blocks=1)


def _example(value: float = 1.0) -> TrainingExample:
    state = torch.zeros(119, 8, 8)
    policy = torch.zeros(ACTION_SIZE)
    policy[0] = 1.0
    return TrainingExample(state, policy, value)


def test_training_example_owns_validated_cpu_copies() -> None:
    state = torch.zeros(119, 8, 8)
    policy = torch.zeros(ACTION_SIZE)
    policy[12] = 1.0

    example = TrainingExample(state, policy, -1)
    state.fill_(7)
    policy.zero_()

    assert example.state.device.type == "cpu"
    assert example.state.sum().item() == 0
    assert example.policy[12].item() == 1
    assert example.value == -1.0


def test_replay_buffer_is_bounded_and_round_trips_safely(tmp_path: Path) -> None:
    replay = ReplayBuffer(capacity=2, seed=5)
    replay.extend([_example(-1), _example(0), _example(1)])
    destination = tmp_path / "replay.pt"

    replay.save(destination)
    loaded = ReplayBuffer.load(destination, seed=5)

    assert len(replay) == len(loaded) == 2
    values = sorted(example.value for example in loaded.sample(2))
    assert values == [0.0, 1.0]


def test_alpha_zero_loss_matches_its_three_terms_and_backpropagates() -> None:
    model = AlphaZeroNetwork(TINY_CONFIG)
    states = torch.randn(2, 119, 8, 8)
    logits, values = model(states)
    targets = torch.zeros(2, ACTION_SIZE)
    targets[0, 10] = 1.0
    targets[1, 20] = 1.0

    losses = alpha_zero_loss(
        logits,
        values,
        targets,
        torch.tensor([1.0, -1.0]),
        model,
    )
    losses.total.backward()

    assert torch.allclose(losses.total, losses.policy + losses.value + losses.l2)
    assert losses.policy.item() > 0
    assert losses.value.item() >= 0
    assert losses.l2.item() > 0
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_paper_trainer_defaults_and_learning_rate_schedule() -> None:
    config = TrainerConfig()

    assert config.batch_size == 4096
    assert config.momentum == 0.9
    assert config.l2_weight == 1e-4
    assert config.max_steps == 700_000
    assert config.lr_for_step(0) == 0.2
    assert config.lr_for_step(99_999) == 0.2
    assert config.lr_for_step(100_000) == 0.02
    assert config.lr_for_step(300_000) == 0.002
    assert config.lr_for_step(500_000) == 0.0002


def test_tiny_trainer_updates_parameters_and_resumes_step(tmp_path: Path) -> None:
    torch.manual_seed(12)
    model = AlphaZeroNetwork(TINY_CONFIG)
    config = TrainerConfig(batch_size=2, max_steps=5)
    trainer = AlphaZeroTrainer(model, config, device="cpu")
    before = model.stem[0].weight.detach().clone()

    metrics = trainer.train_step([_example(1), _example(-1)])

    assert metrics.step == 1
    assert metrics.batch_size == 2
    assert metrics.learning_rate == 0.2
    assert torch.isfinite(torch.tensor(metrics.total))
    assert not torch.equal(before, model.stem[0].weight)

    checkpoint = tmp_path / "trainer.pt"
    trainer.save_checkpoint(checkpoint, metadata={"run": "test"})
    resumed, metadata = AlphaZeroTrainer.load_checkpoint(
        checkpoint,
        device="cpu",
        config=config,
    )
    assert resumed.global_step == 1
    assert resumed.current_learning_rate == 0.2
    assert metadata["run"] == "test"


def test_game_trajectory_targets_value_from_each_players_perspective() -> None:
    board = chess.Board()
    states: list[chess.Board] = []
    policies: list[dict[chess.Move, float]] = []
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        states.append(board.copy(stack=True))
        move = chess.Move.from_uci(uci)
        policies.append({move: 1.0})
        board.push(move)
    assert board.is_checkmate()

    examples = training_examples_from_game(states, policies, board.outcome())

    assert [example.value for example in examples] == [-1.0, 1.0, -1.0, 1.0]
    assert all(example.policy.sum().item() == pytest.approx(1.0) for example in examples)
