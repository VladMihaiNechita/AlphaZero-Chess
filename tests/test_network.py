"""Architecture, inference, and checkpoint tests for the AlphaZero network."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest
import torch

from chess_game.agents import (
    ACTION_SIZE,
    INPUT_PLANES,
    AlphaZeroEvaluator,
    AlphaZeroNetwork,
    AlphaZeroNetworkConfig,
    CheckpointError,
    load_checkpoint,
    save_checkpoint,
)


TINY_CONFIG = AlphaZeroNetworkConfig(channels=8, residual_blocks=2)


def test_paper_architecture_is_the_default() -> None:
    config = AlphaZeroNetworkConfig()
    model = AlphaZeroNetwork(config)

    assert config.input_planes == 119
    assert config.channels == 256
    assert config.residual_blocks == 19
    assert config.action_planes == 73
    assert len(model.residual_tower) == 19
    assert model.stem[0].kernel_size == (3, 3)
    assert model.stem[0].bias is None
    assert model.policy_head[0].kernel_size == (3, 3)
    assert model.policy_head[-1].kernel_size == (1, 1)
    assert model.value_conv.kernel_size == (1, 1)
    assert model.value_hidden.in_features == 64
    assert model.value_hidden.out_features == 256
    assert model.count_parameters() > 23_000_000


def test_fresh_full_network_has_neutral_tabula_rasa_outputs() -> None:
    board = chess.Board()
    evaluator = AlphaZeroEvaluator(AlphaZeroNetwork(), device="cpu")

    policy, value = evaluator.evaluate(board)

    assert value == 0.0
    assert set(policy) == set(board.legal_moves)
    assert all(probability == pytest.approx(1 / 20) for probability in policy.values())


def test_tiny_network_emits_policy_logits_and_bounded_values() -> None:
    model = AlphaZeroNetwork(TINY_CONFIG)
    inputs = torch.randn(3, INPUT_PLANES, 8, 8)

    policy_logits, values = model(inputs)

    assert policy_logits.shape == (3, ACTION_SIZE)
    assert values.shape == (3,)
    assert torch.isfinite(policy_logits).all()
    assert torch.all((-1.0 <= values) & (values <= 1.0))


def test_neural_evaluator_masks_illegal_actions_and_preserves_boards() -> None:
    model = AlphaZeroNetwork(TINY_CONFIG)
    evaluator = AlphaZeroEvaluator(model, device="cpu")
    boards = [chess.Board(), chess.Board()]
    boards[1].push_uci("e2e4")
    before = [(board.fen(), list(board.move_stack)) for board in boards]

    results = evaluator.evaluate_batch(boards)

    assert len(results) == 2
    for board, (policy, value) in zip(boards, results, strict=True):
        assert set(policy) == set(board.legal_moves)
        assert abs(sum(policy.values()) - 1.0) < 1e-6
        assert all(probability > 0.0 for probability in policy.values())
        assert -1.0 <= value <= 1.0
    assert [(board.fen(), list(board.move_stack)) for board in boards] == before
    assert not evaluator.model.training
    assert not evaluator.is_trained


def test_checkpoint_round_trip_is_strict_and_marks_evaluator_trained(
    tmp_path: Path,
) -> None:
    torch.manual_seed(123)
    model = AlphaZeroNetwork(TINY_CONFIG)
    checkpoint = tmp_path / "network.pt"
    save_checkpoint(
        checkpoint,
        model,
        metadata={"training_step": 17, "metrics": {"loss": 1.25}},
    )

    restored, metadata = load_checkpoint(
        checkpoint,
        expected_config=TINY_CONFIG,
    )

    assert restored.config == TINY_CONFIG
    assert metadata == {"training_step": 17, "metrics": {"loss": 1.25}}
    for expected, actual in zip(
        model.state_dict().values(),
        restored.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(expected, actual)

    evaluator = AlphaZeroEvaluator(
        checkpoint=checkpoint,
        config=TINY_CONFIG,
        device="cpu",
    )
    assert evaluator.is_trained
    assert evaluator.checkpoint_metadata["training_step"] == 17


def test_checkpoint_rejects_an_expected_architecture_mismatch(tmp_path: Path) -> None:
    checkpoint = tmp_path / "network.pt"
    save_checkpoint(checkpoint, AlphaZeroNetwork(TINY_CONFIG))

    with pytest.raises(CheckpointError, match="config mismatch"):
        load_checkpoint(
            checkpoint,
            expected_config=AlphaZeroNetworkConfig(channels=16, residual_blocks=2),
        )


@pytest.mark.parametrize(
    "bad_config",
    [
        {"input_planes": 0},
        {"channels": 0},
        {"residual_blocks": 0},
        {"action_planes": 0},
        {"channels": True},
    ],
)
def test_network_config_rejects_non_positive_dimensions(
    bad_config: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        AlphaZeroNetworkConfig(**bad_config)  # type: ignore[arg-type]
