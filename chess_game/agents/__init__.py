"""Move-agent implementations for the desktop chess game."""

from .encoding import (
    ACTION_PLANES,
    ACTION_SIZE,
    ENCODING_SCHEMA_VERSION,
    HISTORY_LENGTH,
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
from .evaluation import HeuristicEvaluator
from .interfaces import MoveAgent, PolicyValueEvaluator
from .mcts import MCTSAgent, RootChildStats, SearchConfig, SearchStats
from .network import (
    CHECKPOINT_FORMAT_VERSION,
    NETWORK_ARCHITECTURE_VERSION,
    AlphaZeroNetwork,
    AlphaZeroNetworkConfig,
    CheckpointError,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from .neural_evaluator import AlphaZeroEvaluator

__all__ = [
    "ACTION_PLANES",
    "ACTION_SIZE",
    "CHECKPOINT_FORMAT_VERSION",
    "ENCODING_SCHEMA_VERSION",
    "HISTORY_LENGTH",
    "HeuristicEvaluator",
    "INPUT_PLANES",
    "MCTSAgent",
    "MoveAgent",
    "NETWORK_ARCHITECTURE_VERSION",
    "PolicyValueEvaluator",
    "RootChildStats",
    "SearchConfig",
    "SearchStats",
    "AlphaZeroEvaluator",
    "AlphaZeroNetwork",
    "AlphaZeroNetworkConfig",
    "CheckpointError",
    "count_parameters",
    "decode_move",
    "encode_board",
    "encode_move",
    "flatten_policy_logits",
    "legal_move_indices",
    "legal_move_mask",
    "load_checkpoint",
    "move_probabilities_to_tensor",
    "policy_logits_to_move_probabilities",
    "save_checkpoint",
]
