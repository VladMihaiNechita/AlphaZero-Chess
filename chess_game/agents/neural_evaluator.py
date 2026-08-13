"""Thread-safe neural policy/value evaluation for AlphaZero MCTS."""

from __future__ import annotations

from collections.abc import Sequence
import math
from os import PathLike
from pathlib import Path
import threading
from typing import Any

import chess
import torch

from .encoding import ACTION_SIZE, INPUT_PLANES, encode_board, encode_move
from .interfaces import PolicyValueEvaluator
from .network import (
    AlphaZeroNetwork,
    AlphaZeroNetworkConfig,
    load_checkpoint,
)


class AlphaZeroEvaluator:
    """Adapt an :class:`AlphaZeroNetwork` to ``PolicyValueEvaluator``.

    A checkpoint is optional.  Without one, the evaluator owns a freshly
    Kaiming-initialized model and ``is_trained`` is false.  Inference is
    serialized because a single PyTorch module may be shared by concurrent
    MCTS jobs.  Every supplied board is copied with its move stack before
    encoding, and neither evaluation method mutates caller-owned boards.
    """

    def __init__(
        self,
        model: AlphaZeroNetwork | None = None,
        *,
        checkpoint: str | PathLike[str] | None = None,
        device: torch.device | str | None = None,
        config: AlphaZeroNetworkConfig | None = None,
    ) -> None:
        if model is not None and not isinstance(model, AlphaZeroNetwork):
            raise TypeError("model must be an AlphaZeroNetwork")
        if config is not None and not isinstance(config, AlphaZeroNetworkConfig):
            raise TypeError("config must be an AlphaZeroNetworkConfig")
        if checkpoint is not None and model is not None:
            raise ValueError("supply either model or checkpoint, not both")
        if model is not None and config is not None:
            raise ValueError("config is only used when constructing or loading a model")

        self.device = self._resolve_device(device)
        self.checkpoint_path: Path | None = None
        self.checkpoint_metadata: dict[str, Any] = {}

        if checkpoint is not None:
            loaded_model, metadata = load_checkpoint(
                checkpoint,
                device=self.device,
                expected_config=config,
            )
            self.model = loaded_model
            self.checkpoint_path = Path(checkpoint)
            self.checkpoint_metadata = metadata
            self.is_trained = True
        else:
            if model is None:
                model = AlphaZeroNetwork(config or AlphaZeroNetworkConfig())
            self.model = model.to(self.device)
            self.is_trained = False

        self._validate_encoding_compatibility()
        self.model.eval()
        self._lock = threading.RLock()

    def evaluate(
        self,
        board: chess.Board,
    ) -> tuple[dict[chess.Move, float], float]:
        """Return legal move priors and side-to-move value for one board."""

        if not isinstance(board, chess.Board):
            raise TypeError("board must be a chess.Board")
        return self.evaluate_batch([board])[0]

    def evaluate_batch(
        self,
        boards: Sequence[chess.Board],
    ) -> list[tuple[dict[chess.Move, float], float]]:
        """Evaluate a sequence of boards in one network forward pass.

        Each policy is a normalized mapping containing exactly the legal moves
        in its corresponding position.  Terminal positions have an empty
        policy; their returned value is still the network's bounded estimate.
        """

        if isinstance(boards, (str, bytes)) or not isinstance(boards, Sequence):
            raise TypeError("boards must be a sequence of chess.Board objects")
        for board in boards:
            if not isinstance(board, chess.Board):
                raise TypeError("every item in boards must be a chess.Board")
        if not boards:
            return []

        with self._lock:
            snapshots = [board.copy(stack=True) for board in boards]
            model_dtype = self._model_dtype()
            encoded = torch.stack(
                [
                    encode_board(
                        board,
                        dtype=model_dtype,
                        device=self.device,
                    )
                    for board in snapshots
                ]
            )

            self.model.eval()
            with torch.inference_mode():
                policy_logits, values = self.model(encoded)

            expected_policy_shape = (len(snapshots), ACTION_SIZE)
            if tuple(policy_logits.shape) != expected_policy_shape:
                raise RuntimeError(
                    "network returned policy logits with shape "
                    f"{tuple(policy_logits.shape)}; expected {expected_policy_shape}"
                )
            if tuple(values.shape) != (len(snapshots),):
                raise RuntimeError(
                    "network returned values with shape "
                    f"{tuple(values.shape)}; expected ({len(snapshots)},)"
                )

            results: list[tuple[dict[chess.Move, float], float]] = []
            for row, snapshot in enumerate(snapshots):
                policy = self._legal_policy(snapshot, policy_logits[row])
                raw_value = float(values[row].detach().cpu().item())
                value = raw_value if math.isfinite(raw_value) else 0.0
                value = max(-1.0, min(1.0, value))
                results.append((policy, value))
            return results

    def _legal_policy(
        self,
        board: chess.Board,
        logits: torch.Tensor,
    ) -> dict[chess.Move, float]:
        """Mask ``logits`` to legal actions and apply stable softmax."""

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {}

        action_indices = [encode_move(board, move) for move in legal_moves]
        index_tensor = torch.tensor(
            action_indices,
            dtype=torch.long,
            device=logits.device,
        )
        selected = logits.index_select(0, index_tensor).to(torch.float32)
        selected = torch.nan_to_num(
            selected,
            nan=-1.0e9,
            posinf=1.0e9,
            neginf=-1.0e9,
        )
        selected = selected - selected.max()
        weights = selected.exp()
        total = weights.sum()
        if not bool(torch.isfinite(total).item()) or float(total.item()) <= 0.0:
            probabilities = torch.full_like(weights, 1.0 / len(legal_moves))
        else:
            probabilities = weights / total
        probability_values = probabilities.detach().cpu().tolist()
        return dict(zip(legal_moves, probability_values, strict=True))

    def _validate_encoding_compatibility(self) -> None:
        config = self.model.config
        if config.input_planes != INPUT_PLANES:
            raise ValueError(
                "model input planes do not match the chess encoding: "
                f"expected {INPUT_PLANES}, got {config.input_planes}"
            )
        if self.model.action_size != ACTION_SIZE:
            raise ValueError(
                "model policy size does not match the chess action encoding: "
                f"expected {ACTION_SIZE}, got {self.model.action_size}"
            )

    def _model_dtype(self) -> torch.dtype:
        try:
            return next(self.model.parameters()).dtype
        except StopIteration as error:  # Defensive: this architecture has parameters.
            raise RuntimeError("network has no parameters") from error

    @staticmethod
    def _resolve_device(device: torch.device | str | None) -> torch.device:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(device)


# A runtime assertion documents and checks the intended structural interface.
assert isinstance(
    AlphaZeroEvaluator.__new__(AlphaZeroEvaluator),
    PolicyValueEvaluator,
)


__all__ = ["AlphaZeroEvaluator"]
