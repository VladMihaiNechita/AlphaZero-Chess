"""Generate AlphaZero self-play games and training examples.

The published chess configuration used 800 searches per move, Dirichlet root
noise ``alpha=0.3`` mixed at 25%, proportional root-visit sampling for the
first 30 plies, greedy play afterwards, and a 512-ply game limit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import threading

import chess

from .agents import MCTSAgent, PolicyValueEvaluator, SearchConfig
from .training import (
    PAPER_MAX_GAME_PLIES,
    PAPER_SAMPLING_PLIES,
    TrainingExample,
    training_examples_from_game,
)


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """Published AlphaZero chess self-play defaults."""

    simulations: int = 800
    sampling_plies: int = PAPER_SAMPLING_PLIES
    max_plies: int = PAPER_MAX_GAME_PLIES
    c_base: float = 19_652.0
    c_init: float = 1.25
    root_dirichlet_alpha: float = 0.3
    root_noise_fraction: float = 0.25

    def __post_init__(self) -> None:
        for name in ("simulations", "max_plies"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_plies > PAPER_MAX_GAME_PLIES:
            raise ValueError(
                f"max_plies cannot exceed the paper's {PAPER_MAX_GAME_PLIES}-ply cap"
            )
        if type(self.sampling_plies) is not int or self.sampling_plies < 0:
            raise ValueError("sampling_plies must be a non-negative integer")
        for name in ("c_base", "c_init", "root_dirichlet_alpha"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be a positive finite number")
        fraction = self.root_noise_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError("root_noise_fraction must be in [0, 1]")
        if not math.isfinite(float(fraction)) or not 0.0 <= float(fraction) <= 1.0:
            raise ValueError("root_noise_fraction must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class SelfPlayResult:
    """One finished (or cancelled) self-play attempt."""

    examples: tuple[TrainingExample, ...]
    outcome: int | None
    moves: tuple[chess.Move, ...]
    cancelled: bool = False

    @property
    def move_count(self) -> int:
        return len(self.moves)

    @property
    def plies(self) -> int:
        return len(self.moves)


class SelfPlayRunner:
    """Play both colors with one neural-guided MCTS evaluator."""

    def __init__(
        self,
        evaluator: PolicyValueEvaluator,
        config: SelfPlayConfig = SelfPlayConfig(),
        *,
        seed: int | None = None,
    ) -> None:
        if not isinstance(config, SelfPlayConfig):
            raise TypeError("config must be a SelfPlayConfig")
        if seed is not None and type(seed) is not int:
            raise TypeError("seed must be an integer or None")
        self.evaluator = evaluator
        self.config = config
        self._rng = random.Random(seed)
        search_config = SearchConfig(
            simulations=config.simulations,
            c_base=config.c_base,
            c_init=config.c_init,
            temperature=0.0,
            root_dirichlet_alpha=config.root_dirichlet_alpha,
            root_noise_fraction=config.root_noise_fraction,
        )
        self.agent = MCTSAgent(search_config, evaluator=evaluator, seed=seed)

    def play_game(
        self,
        cancel_event: threading.Event | None = None,
    ) -> SelfPlayResult:
        """Play one game and return finalized current-player training targets.

        Cancellation returns the partial move list but no examples, because an
        unfinished game's positions have no valid outcome label. Reaching the
        published 512-ply cap is scored as a draw.
        """

        board = chess.Board()
        states: list[chess.Board] = []
        policies: list[dict[chess.Move, float]] = []

        while (
            not board.is_game_over(claim_draw=True)
            and len(board.move_stack) < self.config.max_plies
        ):
            if cancel_event is not None and cancel_event.is_set():
                return SelfPlayResult((), None, tuple(board.move_stack), True)

            state = board.copy(stack=True)
            move = self.agent.choose_move(state, cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                return SelfPlayResult((), None, tuple(board.move_stack), True)
            if move is None:
                break

            is_sampling_phase = len(board.move_stack) < self.config.sampling_plies
            # The training target is always the normalized visit distribution.
            # Temperature changes only the played action: the official
            # pseudocode stores raw N(s,a)/sum(N) even after play becomes
            # greedy at ply 30.
            policy = self.agent.root_policy(temperature=1.0)
            if not policy:
                break
            selected = (
                self._sample_move(policy)
                if is_sampling_phase
                else max(
                    policy,
                    key=lambda candidate: (policy[candidate], candidate.uci()),
                )
            )
            states.append(state)
            policies.append(policy)
            board.push(selected)

        capped = (
            len(board.move_stack) >= self.config.max_plies
            and not board.is_game_over(claim_draw=True)
        )
        outcome = None if capped else board.outcome(claim_draw=True)
        winner = None if outcome is None else outcome.winner
        examples = training_examples_from_game(states, policies, winner)
        white_outcome = 0 if winner is None else (1 if winner == chess.WHITE else -1)
        return SelfPlayResult(
            tuple(examples),
            white_outcome,
            tuple(board.move_stack),
            False,
        )

    # Natural shorthand for workers that treat runners as callables.
    run = play_game

    def _sample_move(self, policy: dict[chess.Move, float]) -> chess.Move:
        threshold = self._rng.random()
        cumulative = 0.0
        last_move: chess.Move | None = None
        for move, probability in policy.items():
            cumulative += probability
            last_move = move
            if threshold < cumulative:
                return move
        if last_move is None:  # Defensive; callers reject an empty policy.
            raise ValueError("cannot sample an empty policy")
        return last_move


__all__ = ["SelfPlayConfig", "SelfPlayResult", "SelfPlayRunner"]
