"""Paper-aligned training utilities for the AlphaZero chess network.

This module deliberately contains the reusable, local training core rather
than the distributed infrastructure used by DeepMind.  The published chess
run used 5,000 self-play actors and generated roughly 44 million games; a
single-machine command line program cannot reproduce that data pipeline, but
it can use the same targets, loss, optimizer, and learning-rate schedule.

Replay files and checkpoints contain only primitive metadata and tensors and
are loaded with ``torch.load(..., weights_only=True)``.  They are versioned by
the action/state encoding schema so incompatible data fails loudly.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from os import PathLike
from pathlib import Path
import random
import threading
from typing import Any, ClassVar, TypeAlias

import chess
import torch
from torch import nn
from torch.nn import functional as F

from .agents.encoding import (
    ACTION_SIZE,
    ENCODING_SCHEMA_VERSION,
    INPUT_PLANES,
    encode_board,
    move_probabilities_to_tensor,
)
from .agents.network import (
    AlphaZeroNetwork,
    load_checkpoint as load_model_checkpoint,
    save_checkpoint as save_model_checkpoint,
)


REPLAY_FORMAT_VERSION = 1
TRAINER_METADATA_VERSION = 1
PAPER_SELF_PLAY_ACTORS = 5_000
PAPER_MAX_GAME_PLIES = 512
PAPER_SAMPLING_PLIES = 30

_REPLAY_FIELDS = {
    "format_version",
    "encoding_schema_version",
    "capacity",
    "states",
    "policies",
    "values",
}
_TRAINER_CONFIG_FIELDS = {
    "batch_size",
    "momentum",
    "weight_decay",
    "learning_rate_schedule",
    "max_steps",
}
_TRAINER_METADATA_KEY = "alpha_zero_trainer"


class ReplayBufferError(ValueError):
    """Raised when a replay file is malformed or incompatible."""


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """One AlphaZero target ``(state, search policy, game outcome)``.

    ``value`` is always from the perspective of the player to move in
    ``state``.  Tensors are detached, converted to contiguous ``float32`` CPU
    tensors, and cloned so subsequent caller mutation cannot corrupt replay
    data.
    """

    state: torch.Tensor
    policy: torch.Tensor
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.state, torch.Tensor):
            raise TypeError("state must be a torch.Tensor")
        if tuple(self.state.shape) != (INPUT_PLANES, 8, 8):
            raise ValueError(f"state must have shape [{INPUT_PLANES}, 8, 8]")
        state = self.state.detach().to(device="cpu", dtype=torch.float32)
        state = state.contiguous().clone()
        if not bool(torch.isfinite(state).all()):
            raise ValueError("state must contain only finite values")

        if not isinstance(self.policy, torch.Tensor):
            raise TypeError("policy must be a torch.Tensor")
        if tuple(self.policy.shape) != (ACTION_SIZE,):
            raise ValueError(f"policy must have shape [{ACTION_SIZE}]")
        policy = self.policy.detach().to(device="cpu", dtype=torch.float32)
        policy = policy.contiguous().clone()
        if not bool(torch.isfinite(policy).all()) or bool((policy < 0).any()):
            raise ValueError("policy must contain finite non-negative values")
        policy_sum = float(policy.sum().item())
        if not math.isclose(policy_sum, 1.0, rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError("policy must be a probability distribution summing to 1")

        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise TypeError("value must be a finite number in [-1, 1]")
        value = float(self.value)
        if not math.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("value must be a finite number in [-1, 1]")

        object.__setattr__(self, "state", state)
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "value", value)


class ReplayBuffer:
    """A thread-safe, bounded FIFO buffer of training positions.

    Capacity is measured in positions, not complete games.  Once full, adding
    an example evicts the oldest position.  Sampling is uniform without
    replacement, matching uniform sampling over stored positions.
    """

    encoding_schema_version: ClassVar[str] = ENCODING_SCHEMA_VERSION

    def __init__(self, capacity: int = 1_000_000, *, seed: int | None = None) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise TypeError("seed must be an integer or None")
        self.capacity = capacity
        self._examples: deque[TrainingExample] = deque(maxlen=capacity)
        self._random = random.Random(seed)
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._examples)

    def __bool__(self) -> bool:
        return len(self) > 0

    def add(self, example: TrainingExample) -> None:
        """Append one example, evicting the oldest example when full."""

        if not isinstance(example, TrainingExample):
            raise TypeError("example must be a TrainingExample")
        with self._lock:
            self._examples.append(example)

    def extend(self, examples: Iterable[TrainingExample]) -> None:
        """Append several examples in iteration order."""

        for example in examples:
            self.add(example)

    def clear(self) -> None:
        """Remove every stored example."""

        with self._lock:
            self._examples.clear()

    def sample(self, batch_size: int) -> list[TrainingExample]:
        """Uniformly sample distinct positions from the current snapshot."""

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        with self._lock:
            size = len(self._examples)
            if batch_size > size:
                raise ValueError(
                    f"cannot sample {batch_size} examples from a buffer of {size}"
                )
            return self._random.sample(list(self._examples), batch_size)

    def save(self, path: str | PathLike[str]) -> None:
        """Write a versioned, weights-only-safe replay file."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            examples = list(self._examples)

        if examples:
            states = torch.stack([example.state for example in examples])
            policies = torch.stack([example.policy for example in examples])
            values = torch.tensor(
                [example.value for example in examples],
                dtype=torch.float32,
            )
        else:
            states = torch.empty((0, INPUT_PLANES, 8, 8), dtype=torch.float32)
            policies = torch.empty((0, ACTION_SIZE), dtype=torch.float32)
            values = torch.empty((0,), dtype=torch.float32)

        payload = {
            "format_version": REPLAY_FORMAT_VERSION,
            "encoding_schema_version": ENCODING_SCHEMA_VERSION,
            "capacity": self.capacity,
            "states": states,
            "policies": policies,
            "values": values,
        }
        torch.save(payload, destination)

    @classmethod
    def load(
        cls,
        path: str | PathLike[str],
        *,
        capacity: int | None = None,
        seed: int | None = None,
    ) -> ReplayBuffer:
        """Load and strictly validate a replay file on CPU.

        Supplying ``capacity`` changes the new buffer's bound.  If it is
        smaller than the saved data, the newest positions are retained.
        """

        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise ReplayBufferError(f"could not load replay buffer: {error}") from error
        if not isinstance(payload, Mapping):
            raise ReplayBufferError("replay root must be a mapping")
        keys = set(payload)
        if keys != _REPLAY_FIELDS:
            missing = sorted(_REPLAY_FIELDS - keys)
            unexpected = sorted(keys - _REPLAY_FIELDS, key=str)
            raise ReplayBufferError(
                "replay fields do not match the supported format "
                f"(missing={missing}, unexpected={unexpected})"
            )
        if payload["format_version"] != REPLAY_FORMAT_VERSION:
            raise ReplayBufferError(
                "replay format version mismatch: expected "
                f"{REPLAY_FORMAT_VERSION}, got {payload['format_version']!r}"
            )
        if payload["encoding_schema_version"] != ENCODING_SCHEMA_VERSION:
            raise ReplayBufferError(
                "replay encoding schema mismatch: expected "
                f"{ENCODING_SCHEMA_VERSION!r}, got "
                f"{payload['encoding_schema_version']!r}"
            )

        saved_capacity = payload["capacity"]
        if type(saved_capacity) is not int or saved_capacity <= 0:
            raise ReplayBufferError("replay capacity must be a positive integer")
        if capacity is None:
            requested_capacity = saved_capacity
        else:
            if type(capacity) is not int or capacity <= 0:
                raise ValueError("capacity must be a positive integer")
            requested_capacity = capacity

        states = payload["states"]
        policies = payload["policies"]
        values = payload["values"]
        if not all(isinstance(item, torch.Tensor) for item in (states, policies, values)):
            raise ReplayBufferError("replay states, policies, and values must be tensors")
        if states.ndim != 4 or tuple(states.shape[1:]) != (INPUT_PLANES, 8, 8):
            raise ReplayBufferError(
                f"replay states must have shape [N, {INPUT_PLANES}, 8, 8]"
            )
        if policies.ndim != 2 or policies.shape[1] != ACTION_SIZE:
            raise ReplayBufferError(
                f"replay policies must have shape [N, {ACTION_SIZE}]"
            )
        if values.ndim != 1:
            raise ReplayBufferError("replay values must have shape [N]")
        size = states.shape[0]
        if policies.shape[0] != size or values.shape[0] != size:
            raise ReplayBufferError("replay tensor lengths do not match")
        if size > saved_capacity:
            raise ReplayBufferError("replay contains more positions than its capacity")

        buffer = cls(requested_capacity, seed=seed)
        start = max(0, size - requested_capacity)
        try:
            for index in range(start, size):
                buffer.add(
                    TrainingExample(
                        state=states[index],
                        policy=policies[index],
                        value=float(values[index].item()),
                    )
                )
        except (TypeError, ValueError) as error:
            raise ReplayBufferError(f"invalid replay example: {error}") from error
        return buffer


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """Differentiable AlphaZero loss components.

    ``l2`` is the already-weighted regularization contribution, so
    ``total == policy + value + l2``.
    """

    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    l2: torch.Tensor


def _flatten_values(values: torch.Tensor, name: str, batch_size: int) -> torch.Tensor:
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if values.ndim == 2 and values.shape[1] == 1:
        values = values.squeeze(1)
    if values.ndim != 1 or values.shape[0] != batch_size:
        raise ValueError(f"{name} must have shape [batch] or [batch, 1]")
    return values


def alpha_zero_loss(
    policy_logits: torch.Tensor,
    predicted_values: torch.Tensor,
    target_policy: torch.Tensor,
    target_values: torch.Tensor,
    model: nn.Module,
    l2_weight: float = 1e-4,
) -> LossBreakdown:
    """Compute ``MSE - pi*log_softmax(p) + c*||theta||^2``.

    The optimizer must not apply a second weight-decay term when using this
    function.  Policy and value losses are means over the batch; L2 is an
    explicit sum over every trainable model parameter, as in the paper.
    """

    if not isinstance(policy_logits, torch.Tensor):
        raise TypeError("policy_logits must be a torch.Tensor")
    if policy_logits.ndim != 2 or policy_logits.shape[1] != ACTION_SIZE:
        raise ValueError(f"policy_logits must have shape [batch, {ACTION_SIZE}]")
    batch_size = policy_logits.shape[0]
    if batch_size == 0:
        raise ValueError("loss requires a non-empty batch")
    if not isinstance(target_policy, torch.Tensor):
        raise TypeError("target_policy must be a torch.Tensor")
    if tuple(target_policy.shape) != tuple(policy_logits.shape):
        raise ValueError("target_policy must have the same shape as policy_logits")
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if isinstance(l2_weight, bool) or not isinstance(l2_weight, (int, float)):
        raise TypeError("l2_weight must be a finite non-negative number")
    l2_weight = float(l2_weight)
    if not math.isfinite(l2_weight) or l2_weight < 0.0:
        raise ValueError("l2_weight must be a finite non-negative number")

    predicted_values = _flatten_values(
        predicted_values,
        "predicted_values",
        batch_size,
    )
    target_values = _flatten_values(target_values, "target_values", batch_size)
    target_policy = target_policy.to(
        device=policy_logits.device,
        dtype=policy_logits.dtype,
    )
    target_values = target_values.to(
        device=predicted_values.device,
        dtype=predicted_values.dtype,
    )

    if not bool(torch.isfinite(target_policy).all()) or bool((target_policy < 0).any()):
        raise ValueError("target_policy must be finite and non-negative")
    row_sums = target_policy.sum(dim=1)
    if not bool(
        torch.allclose(
            row_sums,
            torch.ones_like(row_sums),
            rtol=1e-4,
            atol=1e-5,
        )
    ):
        raise ValueError("each target_policy row must sum to 1")
    if not bool(torch.isfinite(target_values).all()):
        raise ValueError("target_values must be finite")

    policy_loss = -(
        target_policy * F.log_softmax(policy_logits, dim=1)
    ).sum(dim=1).mean()
    value_loss = F.mse_loss(predicted_values, target_values)
    squared_weights = policy_logits.new_zeros(())
    for parameter in model.parameters():
        if parameter.requires_grad:
            squared_weights = squared_weights + parameter.square().sum()
    l2_loss = squared_weights * l2_weight
    total_loss = policy_loss + value_loss + l2_loss
    return LossBreakdown(
        total=total_loss,
        policy=policy_loss,
        value=value_loss,
        l2=l2_loss,
    )


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    """Published AlphaZero chess optimizer defaults."""

    batch_size: int = 4_096
    momentum: float = 0.9
    weight_decay: float = 1e-4
    learning_rate_schedule: tuple[tuple[int, float], ...] = (
        (0, 0.2),
        (100_000, 0.02),
        (300_000, 0.002),
        (500_000, 0.0002),
    )
    max_steps: int = 700_000

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(self.max_steps) is not int or self.max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        for name, value, lower, upper in (
            ("momentum", self.momentum, 0.0, 1.0),
            ("weight_decay", self.weight_decay, 0.0, None),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < lower:
                raise ValueError(f"{name} must be finite and at least {lower}")
            if upper is not None and numeric >= upper:
                raise ValueError(f"{name} must be less than {upper}")

        schedule = tuple(tuple(entry) for entry in self.learning_rate_schedule)
        if not schedule or schedule[0][0] != 0:
            raise ValueError("learning_rate_schedule must begin at step 0")
        previous_step = -1
        normalized: list[tuple[int, float]] = []
        for entry in schedule:
            if len(entry) != 2:
                raise ValueError("learning-rate entries must be (step, rate) pairs")
            step, rate = entry
            if type(step) is not int or step <= previous_step:
                raise ValueError("learning-rate steps must be strictly increasing integers")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise TypeError("learning rates must be finite positive numbers")
            rate = float(rate)
            if not math.isfinite(rate) or rate <= 0.0:
                raise ValueError("learning rates must be finite positive numbers")
            normalized.append((step, rate))
            previous_step = step
        object.__setattr__(self, "momentum", float(self.momentum))
        object.__setattr__(self, "weight_decay", float(self.weight_decay))
        object.__setattr__(self, "learning_rate_schedule", tuple(normalized))

    @property
    def l2_weight(self) -> float:
        """Alias emphasizing that decay is applied explicitly in the loss."""

        return self.weight_decay

    def learning_rate_for_step(self, step: int) -> float:
        """Return the piecewise-constant rate for a zero-based update step."""

        if type(step) is not int or step < 0:
            raise ValueError("step must be a non-negative integer")
        learning_rate = self.learning_rate_schedule[0][1]
        for boundary, candidate in self.learning_rate_schedule:
            if step < boundary:
                break
            learning_rate = candidate
        return learning_rate

    # Short spelling useful to schedulers and interactive experiments.
    lr_for_step = learning_rate_for_step

    def to_dict(self) -> dict[str, object]:
        """Return primitive checkpoint metadata."""

        return {
            "batch_size": self.batch_size,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
            "learning_rate_schedule": [
                [step, rate] for step, rate in self.learning_rate_schedule
            ],
            "max_steps": self.max_steps,
        }

    @classmethod
    def from_dict(cls, raw: object) -> TrainerConfig:
        """Construct a config from strictly validated primitive metadata."""

        if not isinstance(raw, Mapping):
            raise ValueError("trainer config must be a mapping")
        keys = set(raw)
        if keys != _TRAINER_CONFIG_FIELDS:
            missing = sorted(_TRAINER_CONFIG_FIELDS - keys)
            unexpected = sorted(keys - _TRAINER_CONFIG_FIELDS, key=str)
            raise ValueError(
                "trainer config fields do not match "
                f"(missing={missing}, unexpected={unexpected})"
            )
        raw_schedule = raw["learning_rate_schedule"]
        if not isinstance(raw_schedule, (list, tuple)):
            raise ValueError("learning_rate_schedule must be a sequence")
        try:
            schedule = tuple((entry[0], entry[1]) for entry in raw_schedule)
            return cls(
                batch_size=raw["batch_size"],
                momentum=raw["momentum"],
                weight_decay=raw["weight_decay"],
                learning_rate_schedule=schedule,
                max_steps=raw["max_steps"],
            )
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid trainer config: {error}") from error


@dataclass(frozen=True, slots=True)
class TrainingStepResult:
    """Detached scalar metrics for one completed optimizer update."""

    step: int
    batch_size: int
    learning_rate: float
    total: float
    policy: float
    value: float
    l2: float

    @property
    def total_loss(self) -> float:
        return self.total

    @property
    def policy_loss(self) -> float:
        return self.policy

    @property
    def value_loss(self) -> float:
        return self.value

    @property
    def l2_loss(self) -> float:
        return self.l2


class AlphaZeroTrainer:
    """SGD-with-momentum trainer for a policy/value model."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig = TrainerConfig(),
        *,
        device: torch.device | str | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(config, TrainerConfig):
            raise TypeError("config must be a TrainerConfig")
        parameters = list(model.parameters())
        if not parameters:
            raise ValueError("model must have trainable parameters")
        if device is None:
            resolved_device = parameters[0].device
        else:
            resolved_device = torch.device(device)
        self.model = model.to(resolved_device)
        self.config = config
        self.device = resolved_device
        self.step = 0
        # L2 is explicit in alpha_zero_loss. Setting optimizer weight_decay as
        # well would apply the paper's regularizer twice.
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=config.learning_rate_for_step(0),
            momentum=config.momentum,
            weight_decay=0.0,
        )

    @property
    def global_step(self) -> int:
        return self.step

    @property
    def current_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _set_learning_rate(self, step: int) -> float:
        learning_rate = self.config.learning_rate_for_step(step)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    def _collate(
        self,
        examples: Sequence[TrainingExample],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not examples:
            raise ValueError("train_step requires at least one example")
        if not all(isinstance(example, TrainingExample) for example in examples):
            raise TypeError("every batch item must be a TrainingExample")
        states = torch.stack([example.state for example in examples]).to(self.device)
        policies = torch.stack([example.policy for example in examples]).to(self.device)
        values = torch.tensor(
            [example.value for example in examples],
            dtype=torch.float32,
            device=self.device,
        )
        return states, policies, values

    def train_step(
        self,
        batch: Sequence[TrainingExample] | ReplayBuffer,
    ) -> TrainingStepResult:
        """Run one optimizer update and return detached loss metrics.

        Passing a replay buffer samples ``config.batch_size`` positions.
        Passing a sequence trains on that sequence as-is, which is convenient
        for tests and for callers that perform their own sampling.
        """

        if self.step >= self.config.max_steps:
            raise RuntimeError(
                f"trainer has reached its maximum of {self.config.max_steps} steps"
            )
        if isinstance(batch, ReplayBuffer):
            examples = batch.sample(self.config.batch_size)
        elif isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
            examples = list(batch)
        else:
            raise TypeError("batch must be a sequence of examples or a ReplayBuffer")

        states, target_policy, target_values = self._collate(examples)
        learning_rate = self._set_learning_rate(self.step)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(states)
        if not isinstance(outputs, tuple) or len(outputs) != 2:
            raise TypeError("model must return (policy_logits, predicted_values)")
        policy_logits, predicted_values = outputs
        losses = alpha_zero_loss(
            policy_logits,
            predicted_values,
            target_policy,
            target_values,
            self.model,
            l2_weight=self.config.l2_weight,
        )
        losses.total.backward()
        self.optimizer.step()
        self.step += 1
        return TrainingStepResult(
            step=self.step,
            batch_size=len(examples),
            learning_rate=learning_rate,
            total=float(losses.total.detach().item()),
            policy=float(losses.policy.detach().item()),
            value=float(losses.value.detach().item()),
            l2=float(losses.l2.detach().item()),
        )

    def save_checkpoint(
        self,
        path: str | PathLike[str],
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Save model weights plus safe trainer configuration and step metadata.

        The shared model checkpoint helper intentionally stores no optimizer
        object.  Resuming therefore restores weights, step, schedule, and SGD
        settings, but starts with fresh momentum buffers.
        """

        if not isinstance(self.model, AlphaZeroNetwork):
            raise TypeError("checkpoint saving requires an AlphaZeroNetwork")
        copied_metadata: dict[str, object] = dict(metadata or {})
        if _TRAINER_METADATA_KEY in copied_metadata:
            raise ValueError(f"metadata key {_TRAINER_METADATA_KEY!r} is reserved")
        copied_metadata[_TRAINER_METADATA_KEY] = {
            "format_version": TRAINER_METADATA_VERSION,
            "step": self.step,
            "config": self.config.to_dict(),
            "optimizer": "SGD",
            "momentum_state_saved": False,
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_model_checkpoint(destination, self.model, metadata=copied_metadata)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | PathLike[str],
        *,
        device: torch.device | str = "cpu",
        config: TrainerConfig | None = None,
    ) -> tuple[AlphaZeroTrainer, dict[str, Any]]:
        """Resume model weights and trainer step from a safe model checkpoint."""

        model, metadata = load_model_checkpoint(path, device=device)
        raw_trainer = metadata.get(_TRAINER_METADATA_KEY)
        saved_step = 0
        saved_config: TrainerConfig | None = None
        if raw_trainer is not None:
            if not isinstance(raw_trainer, Mapping):
                raise ValueError("checkpoint trainer metadata must be a mapping")
            expected_fields = {
                "format_version",
                "step",
                "config",
                "optimizer",
                "momentum_state_saved",
            }
            if set(raw_trainer) != expected_fields:
                raise ValueError("checkpoint trainer metadata fields do not match")
            if raw_trainer["format_version"] != TRAINER_METADATA_VERSION:
                raise ValueError("checkpoint trainer metadata version mismatch")
            if raw_trainer["optimizer"] != "SGD":
                raise ValueError("checkpoint trainer optimizer is not SGD")
            saved_step = raw_trainer["step"]
            if type(saved_step) is not int or saved_step < 0:
                raise ValueError("checkpoint trainer step must be non-negative")
            saved_config = TrainerConfig.from_dict(raw_trainer["config"])

        effective_config = config or saved_config or TrainerConfig()
        if config is not None and saved_config is not None and config != saved_config:
            raise ValueError("requested trainer config differs from checkpoint config")
        if saved_step > effective_config.max_steps:
            raise ValueError("checkpoint step exceeds trainer max_steps")
        trainer = cls(model, effective_config, device=device)
        trainer.step = saved_step
        trainer._set_learning_rate(min(saved_step, effective_config.max_steps))
        return trainer, metadata

    # A natural alternative spelling for clients constructing from a file.
    from_checkpoint = load_checkpoint


RootPolicy: TypeAlias = Mapping[chess.Move, float] | torch.Tensor


def training_examples_from_game(
    states: Sequence[chess.Board],
    root_policies: Sequence[RootPolicy],
    outcome: chess.Outcome | chess.Color | None,
) -> list[TrainingExample]:
    """Convert a completed self-play trajectory into replay examples.

    ``states`` are the positions *before* each selected move and should retain
    their move stacks so :func:`encode_board` can reconstruct history.
    ``root_policies`` are normalized root-visit distributions (for example,
    ``MCTSAgent.root_policy()``).  ``outcome`` may be ``chess.Outcome``, a
    winning colour, or ``None`` for a draw.  Values alternate automatically by
    comparing the winner to each state's side to move.
    """

    if not isinstance(states, Sequence) or isinstance(states, (str, bytes)):
        raise TypeError("states must be a sequence of chess.Board objects")
    if not isinstance(root_policies, Sequence) or isinstance(
        root_policies,
        (str, bytes),
    ):
        raise TypeError("root_policies must be a sequence")
    if len(states) != len(root_policies):
        raise ValueError("states and root_policies must have equal length")
    if len(states) > PAPER_MAX_GAME_PLIES:
        raise ValueError(
            f"self-play trajectories are capped at {PAPER_MAX_GAME_PLIES} plies"
        )
    if isinstance(outcome, chess.Outcome):
        winner = outcome.winner
    elif outcome is None or type(outcome) is bool:
        winner = outcome
    else:
        raise TypeError("outcome must be chess.Outcome, a chess colour, or None")

    examples: list[TrainingExample] = []
    for board, sparse_or_dense_policy in zip(states, root_policies):
        if not isinstance(board, chess.Board):
            raise TypeError("every state must be a chess.Board")
        if isinstance(sparse_or_dense_policy, torch.Tensor):
            if tuple(sparse_or_dense_policy.shape) != (ACTION_SIZE,):
                raise ValueError(f"dense root policies must have shape [{ACTION_SIZE}]")
            policy = sparse_or_dense_policy.detach().to(
                device="cpu",
                dtype=torch.float32,
            ).clone()
        elif isinstance(sparse_or_dense_policy, Mapping):
            policy = move_probabilities_to_tensor(board, sparse_or_dense_policy)
        else:
            raise TypeError("root policies must be move mappings or tensors")
        if not bool(torch.isfinite(policy).all()) or bool((policy < 0).any()):
            raise ValueError("root policies must be finite and non-negative")
        total = float(policy.sum().item())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("root policies must have positive total probability")
        policy /= total
        value = 0.0 if winner is None else (1.0 if winner == board.turn else -1.0)
        examples.append(
            TrainingExample(
                state=encode_board(board),
                policy=policy,
                value=value,
            )
        )
    return examples


# Concise alias retained for data-generation scripts.
make_training_examples = training_examples_from_game


__all__ = [
    "PAPER_MAX_GAME_PLIES",
    "PAPER_SAMPLING_PLIES",
    "PAPER_SELF_PLAY_ACTORS",
    "REPLAY_FORMAT_VERSION",
    "AlphaZeroTrainer",
    "LossBreakdown",
    "ReplayBuffer",
    "ReplayBufferError",
    "TrainerConfig",
    "TrainingExample",
    "TrainingStepResult",
    "alpha_zero_loss",
    "make_training_examples",
    "training_examples_from_game",
]
