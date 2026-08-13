"""PyTorch policy/value network and versioned checkpoints for chess.

The policy head emits convolutional ``[batch, 73, 8, 8]`` data internally,
then permutes it to source-square-major order before flattening.  This is the
action ordering used by :func:`chess_game.agents.encoding.encode_move`:
``((rank * 8 + file) * 73 + move_plane)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .encoding import (
    ACTION_PLANES,
    ENCODING_SCHEMA_VERSION,
    INPUT_PLANES,
)


CHECKPOINT_FORMAT_VERSION = 1
NETWORK_ARCHITECTURE_VERSION = "az-chess-resnet-v1-policy-3x3"
_BOARD_SIZE = 8
_CONFIG_FIELDS = {
    "input_planes",
    "channels",
    "residual_blocks",
    "action_planes",
}
_CHECKPOINT_FIELDS = {
    "format_version",
    "architecture_version",
    "encoding_schema_version",
    "config",
    "model_state_dict",
    "metadata",
}


class CheckpointError(ValueError):
    """Raised when a checkpoint does not match the supported model format."""


@dataclass(frozen=True, slots=True)
class AlphaZeroNetworkConfig:
    """Architecture settings for :class:`AlphaZeroNetwork`.

    The defaults are the 19-block, 256-channel AlphaZero chess architecture.
    Smaller positive values are supported for tests and experiments; changing
    any value changes the checkpoint architecture and is validated on load.
    """

    input_planes: int = INPUT_PLANES
    channels: int = 256
    residual_blocks: int = 19
    action_planes: int = ACTION_PLANES

    def __post_init__(self) -> None:
        for field_name in _CONFIG_FIELDS:
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")

    def to_dict(self) -> dict[str, int]:
        """Return primitive metadata suitable for a safe checkpoint."""

        return asdict(self)


class _ResidualBlock(nn.Module):
    """A pre-activation-free ResNet-v1 block used by AlphaZero."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply two convolutions, add the identity, and activate."""

        residual = inputs
        outputs = self.relu1(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.relu2(outputs + residual)


class AlphaZeroNetwork(nn.Module):
    """AlphaZero-style residual policy/value network for 8x8 chess boards."""

    def __init__(
        self,
        config: AlphaZeroNetworkConfig = AlphaZeroNetworkConfig(),
    ) -> None:
        super().__init__()
        if not isinstance(config, AlphaZeroNetworkConfig):
            raise TypeError("config must be an AlphaZeroNetworkConfig")
        self.config = config

        self.stem = nn.Sequential(
            nn.Conv2d(
                config.input_planes,
                config.channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(config.channels),
            nn.ReLU(inplace=True),
        )
        self.residual_tower = nn.Sequential(
            *(_ResidualBlock(config.channels) for _ in range(config.residual_blocks))
        )

        # The paper's chess policy is spatial.  A 3x3 convolution lets the
        # head inspect neighboring trunk features before projecting to the 73
        # move planes; the final 1x1 convolution supplies one logit per action.
        self.policy_head = nn.Sequential(
            nn.Conv2d(
                config.channels,
                config.channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(config.channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(config.channels, config.action_planes, kernel_size=1),
        )

        self.value_conv = nn.Conv2d(
            config.channels,
            1,
            kernel_size=1,
            bias=False,
        )
        self.value_bn = nn.BatchNorm2d(1)
        self.value_relu = nn.ReLU(inplace=True)
        self.value_hidden = nn.Linear(_BOARD_SIZE * _BOARD_SIZE, 256)
        self.value_hidden_relu = nn.ReLU(inplace=True)
        self.value_output = nn.Linear(256, 1)
        self.value_tanh = nn.Tanh()

        self._initialize_parameters()

    @property
    def action_size(self) -> int:
        """Number of policy logits emitted for each position."""

        return _BOARD_SIZE * _BOARD_SIZE * self.config.action_planes

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits[B, actions], value[B])``.

        Policy logits are flattened in source-square-major order, not raw
        PyTorch channel-major order.
        """

        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor")
        expected_tail = (self.config.input_planes, _BOARD_SIZE, _BOARD_SIZE)
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != expected_tail:
            raise ValueError(
                "inputs must have shape "
                f"[batch, {self.config.input_planes}, 8, 8]"
            )

        features = self.residual_tower(self.stem(inputs))

        policy_map = self.policy_head(features)
        policy_logits = (
            policy_map.permute(0, 2, 3, 1)
            .contiguous()
            .reshape(inputs.shape[0], self.action_size)
        )

        value = self.value_relu(self.value_bn(self.value_conv(features)))
        value = value.flatten(start_dim=1)
        value = self.value_hidden_relu(self.value_hidden(value))
        value = self.value_tanh(self.value_output(value)).squeeze(1)
        return policy_logits, value

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        """Return the number of model parameters.

        By default only parameters participating in optimization are counted.
        """

        return count_parameters(self, trainable_only=trainable_only)

    def _initialize_parameters(self) -> None:
        """Initialize a numerically neutral tabula-rasa network.

        Hidden convolutions and linear layers use Kaiming initialization.  The
        second batch-normalization scale in each residual branch is zeroed so
        the untrained 19-block tower begins as an identity refinement of the
        stem instead of exploding while batch-normalization statistics are
        still empty.  The final policy and value projections start at zero,
        yielding a uniform legal policy and value 0 before any learning.  The
        paper does not prescribe an initialization scheme; these neutral
        outputs make its from-scratch self-play procedure well-defined.
        """

        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for block in self.residual_tower:
            nn.init.zeros_(block.bn2.weight)
        final_policy = self.policy_head[-1]
        nn.init.zeros_(final_policy.weight)
        if final_policy.bias is not None:
            nn.init.zeros_(final_policy.bias)
        nn.init.zeros_(self.value_output.weight)
        nn.init.zeros_(self.value_output.bias)


def count_parameters(
    model: nn.Module,
    *,
    trainable_only: bool = True,
) -> int:
    """Count all, or only trainable, parameters in ``model``."""

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def _normalise_metadata(metadata: Mapping[str, object] | None) -> dict[str, Any]:
    """Copy metadata while allowing only nested, finite primitives."""

    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping with string keys")

    def normalise(value: object, location: str) -> Any:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"metadata value at {location} must be finite")
            return value
        if isinstance(value, (list, tuple)):
            return [
                normalise(item, f"{location}[{index}]")
                for index, item in enumerate(value)
            ]
        if isinstance(value, Mapping):
            copied: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"metadata key at {location} must be a string")
                copied[key] = normalise(item, f"{location}.{key}")
            return copied
        raise TypeError(
            f"metadata value at {location} must contain only primitive values"
        )

    return normalise(metadata, "metadata")


def save_checkpoint(
    path: str | PathLike[str],
    model: AlphaZeroNetwork,
    *,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Save ``model`` in the versioned, weights-only-safe checkpoint format."""

    if not isinstance(model, AlphaZeroNetwork):
        raise TypeError("model must be an AlphaZeroNetwork")
    destination = Path(path)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture_version": NETWORK_ARCHITECTURE_VERSION,
        "encoding_schema_version": ENCODING_SCHEMA_VERSION,
        "config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "metadata": _normalise_metadata(metadata),
    }
    torch.save(payload, destination)


def _read_config(raw_config: object) -> AlphaZeroNetworkConfig:
    if not isinstance(raw_config, Mapping):
        raise CheckpointError("checkpoint config must be a mapping")
    raw_keys = set(raw_config)
    if raw_keys != _CONFIG_FIELDS:
        missing = sorted(_CONFIG_FIELDS - raw_keys)
        unexpected = sorted(raw_keys - _CONFIG_FIELDS, key=str)
        raise CheckpointError(
            "checkpoint config fields do not match this architecture "
            f"(missing={missing}, unexpected={unexpected})"
        )
    try:
        return AlphaZeroNetworkConfig(
            input_planes=raw_config["input_planes"],
            channels=raw_config["channels"],
            residual_blocks=raw_config["residual_blocks"],
            action_planes=raw_config["action_planes"],
        )
    except (TypeError, ValueError) as error:
        raise CheckpointError(f"invalid checkpoint network config: {error}") from error


def load_checkpoint(
    path: str | PathLike[str],
    *,
    device: torch.device | str = "cpu",
    expected_config: AlphaZeroNetworkConfig | None = None,
) -> tuple[AlphaZeroNetwork, dict[str, Any]]:
    """Load a checkpoint strictly and return ``(model, metadata)``.

    Tensors are always deserialized onto CPU with ``weights_only=True``.  The
    validated model is moved to ``device`` only after its strict state dict has
    loaded, avoiding accidental device allocations from checkpoint contents.
    """

    if expected_config is not None and not isinstance(
        expected_config,
        AlphaZeroNetworkConfig,
    ):
        raise TypeError("expected_config must be an AlphaZeroNetworkConfig")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise CheckpointError("checkpoint root must be a mapping")
    payload_keys = set(payload)
    if payload_keys != _CHECKPOINT_FIELDS:
        missing = sorted(_CHECKPOINT_FIELDS - payload_keys)
        unexpected = sorted(payload_keys - _CHECKPOINT_FIELDS, key=str)
        raise CheckpointError(
            "checkpoint fields do not match the supported format "
            f"(missing={missing}, unexpected={unexpected})"
        )
    if payload["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            "checkpoint format version mismatch: expected "
            f"{CHECKPOINT_FORMAT_VERSION}, got {payload['format_version']!r}"
        )
    if payload["architecture_version"] != NETWORK_ARCHITECTURE_VERSION:
        raise CheckpointError(
            "checkpoint architecture mismatch: expected "
            f"{NETWORK_ARCHITECTURE_VERSION!r}, got "
            f"{payload['architecture_version']!r}"
        )
    if payload["encoding_schema_version"] != ENCODING_SCHEMA_VERSION:
        raise CheckpointError(
            "checkpoint encoding schema mismatch: expected "
            f"{ENCODING_SCHEMA_VERSION!r}, got "
            f"{payload['encoding_schema_version']!r}"
        )

    config = _read_config(payload["config"])
    if expected_config is not None and config != expected_config:
        raise CheckpointError(
            "checkpoint network config mismatch: expected "
            f"{expected_config.to_dict()}, got {config.to_dict()}"
        )

    raw_state_dict = payload["model_state_dict"]
    if not isinstance(raw_state_dict, Mapping):
        raise CheckpointError("checkpoint model_state_dict must be a mapping")

    model = AlphaZeroNetwork(config)
    try:
        model.load_state_dict(raw_state_dict, strict=True)
    except RuntimeError as error:
        raise CheckpointError(
            f"checkpoint state dict does not match its declared config: {error}"
        ) from error

    try:
        metadata = _normalise_metadata(payload["metadata"])
    except (TypeError, ValueError) as error:
        raise CheckpointError(f"invalid checkpoint metadata: {error}") from error

    model.to(torch.device(device))
    return model, metadata


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "NETWORK_ARCHITECTURE_VERSION",
    "AlphaZeroNetwork",
    "AlphaZeroNetworkConfig",
    "CheckpointError",
    "count_parameters",
    "load_checkpoint",
    "save_checkpoint",
]
