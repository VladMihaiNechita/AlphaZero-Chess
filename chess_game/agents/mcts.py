"""AlphaZero-inspired PUCT Monte Carlo tree search for chess."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import threading
import time

import chess

from .evaluation import HeuristicEvaluator
from .interfaces import PolicyValueEvaluator


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Tunable parameters for :class:`MCTSAgent`.

    Root noise is disabled by default for stable game play.  A training or
    self-play loop should set ``root_noise_fraction=0.25``, matching the
    AlphaZero chess configuration.  ``c_puct`` is retained as a deprecated
    alias for ``c_init``; even when supplied, the logarithmic AlphaZero
    exploration schedule remains active.
    """

    simulations: int = 800
    c_base: float = 19_652.0
    c_init: float = 1.25
    temperature: float = 0.0
    root_dirichlet_alpha: float = 0.3
    root_noise_fraction: float = 0.0
    policy_temperature: float = 1.0
    c_puct: float | None = None

    def __post_init__(self) -> None:
        """Reject configurations that make probability math ill-defined."""

        if type(self.simulations) is not int or self.simulations <= 0:
            raise ValueError("simulations must be a positive integer")
        self._validate_finite("c_base", self.c_base, minimum=0.0, strict=True)
        self._validate_finite("c_init", self.c_init, minimum=0.0, strict=True)
        if self.c_puct is not None:
            self._validate_finite(
                "c_puct",
                self.c_puct,
                minimum=0.0,
                strict=True,
            )
        self._validate_finite("temperature", self.temperature, minimum=0.0)
        self._validate_finite(
            "root_dirichlet_alpha",
            self.root_dirichlet_alpha,
            minimum=0.0,
            strict=True,
        )
        self._validate_finite(
            "root_noise_fraction",
            self.root_noise_fraction,
            minimum=0.0,
            maximum=1.0,
        )
        self._validate_finite(
            "policy_temperature",
            self.policy_temperature,
            minimum=0.0,
            strict=True,
        )

    @property
    def effective_c_init(self) -> float:
        """Initial exploration constant, honoring the legacy alias."""

        return float(self.c_init if self.c_puct is None else self.c_puct)

    def exploration_rate(self, parent_visits: int) -> float:
        """Return AlphaZero's visit-dependent ``C(s)`` exploration rate."""

        if type(parent_visits) is not int or parent_visits < 0:
            raise ValueError("parent_visits must be a non-negative integer")
        # log1p is the numerically stable form of
        # log((1 + N(s) + c_base) / c_base).
        return math.log1p((1.0 + parent_visits) / float(self.c_base)) + (
            self.effective_c_init
        )

    @staticmethod
    def _validate_finite(
        name: str,
        value: float,
        *,
        minimum: float,
        maximum: float | None = None,
        strict: bool = False,
    ) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be a finite number")
        if (strict and numeric <= minimum) or (not strict and numeric < minimum):
            comparison = "greater than" if strict else "at least"
            raise ValueError(f"{name} must be {comparison} {minimum}")
        if maximum is not None and numeric > maximum:
            raise ValueError(f"{name} must be at most {maximum}")


@dataclass(frozen=True, slots=True)
class RootChildStats:
    """Debug information for one candidate move at the search root.

    ``value`` is expressed from the root player's perspective even though the
    internal child node stores value from the next player's perspective.
    """

    move: chess.Move
    prior: float
    visits: int
    value: float
    visit_fraction: float

    @property
    def mean_value(self) -> float:
        """Alias for callers that prefer the more explicit metric name."""

        return self.value


@dataclass(frozen=True, slots=True)
class SearchStats:
    """A snapshot of the most recently completed (or cancelled) search."""

    simulations_completed: int
    elapsed_seconds: float
    root_value: float
    selected_move: chess.Move | None
    root_children: tuple[RootChildStats, ...] = ()

    @property
    def simulations(self) -> int:
        """Short alias for ``simulations_completed``."""

        return self.simulations_completed

    @property
    def children(self) -> tuple[RootChildStats, ...]:
        """Short alias for ``root_children``."""

        return self.root_children

    @property
    def root_child_summaries(self) -> tuple[RootChildStats, ...]:
        """Descriptive alias retained for logs and diagnostic UIs."""

        return self.root_children

    def visit_policy(self, temperature: float = 1.0) -> dict[chess.Move, float]:
        """Return the normalized root visit distribution.

        Positive temperatures compute ``N(s, a) ** (1 / temperature)``.  A
        zero temperature returns a deterministic one-hot greedy policy.  If a
        search was cancelled before any simulation completed, normalized root
        priors provide a useful, legal fallback instead of an invalid all-zero
        target.
        """

        if isinstance(temperature, bool) or not isinstance(
            temperature,
            (int, float),
        ):
            raise ValueError("temperature must be a finite non-negative number")
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be a finite non-negative number")
        if not self.root_children:
            return {}

        visits = [float(child.visits) for child in self.root_children]
        has_visits = any(visits)
        if has_visits:
            base_weights = visits
        else:
            base_weights = [
                child.prior
                if math.isfinite(child.prior) and child.prior > 0.0
                else 0.0
                for child in self.root_children
            ]
            if not any(base_weights):
                base_weights = [1.0] * len(self.root_children)

        if temperature == 0.0:
            best_index = max(
                range(len(self.root_children)),
                key=lambda index: (
                    base_weights[index],
                    self.root_children[index].prior,
                    self.root_children[index].move.uci(),
                ),
            )
            return {
                child.move: 1.0 if index == best_index else 0.0
                for index, child in enumerate(self.root_children)
            }

        inverse_temperature = 1.0 / temperature
        log_weights = [
            math.log(weight) * inverse_temperature if weight > 0.0 else -math.inf
            for weight in base_weights
        ]
        largest = max(log_weights)
        scaled = [
            math.exp(log_weight - largest) if math.isfinite(log_weight) else 0.0
            for log_weight in log_weights
        ]
        total = math.fsum(scaled)
        if total <= 0.0 or not math.isfinite(total):
            probability = 1.0 / len(self.root_children)
            return {child.move: probability for child in self.root_children}
        return {
            child.move: weight / total
            for child, weight in zip(self.root_children, scaled)
        }


class _Node:
    """A tree node whose value is always from its own player-to-move view."""

    __slots__ = ("prior", "visit_count", "value_sum", "children", "expanded")

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: dict[chess.Move, _Node] = {}
        self.expanded = False

    @property
    def mean_value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count else 0.0

    def record(self, value: float) -> None:
        self.visit_count += 1
        self.value_sum += value


class MCTSAgent:
    """Choose chess moves with policy-guided PUCT tree search.

    The supplied evaluator can later be replaced by a neural policy/value
    model without changing the tree search.  The default heuristic makes the
    agent immediately playable using only ``python-chess``.
    """

    name = "MCTS"

    def __init__(
        self,
        config: SearchConfig = SearchConfig(),
        evaluator: PolicyValueEvaluator | None = None,
        seed: int | None = None,
    ) -> None:
        if not isinstance(config, SearchConfig):
            raise TypeError("config must be a SearchConfig")
        self.config = config
        self.evaluator = evaluator if evaluator is not None else HeuristicEvaluator()
        self._rng = random.Random(seed)
        self.last_stats = SearchStats(0, 0.0, 0.0, None)

    def root_policy(self, temperature: float = 1.0) -> dict[chess.Move, float]:
        """Return the latest search's normalized root visit policy."""

        return self.last_stats.visit_policy(temperature)

    def choose_move(
        self,
        board: chess.Board,
        cancel_event: threading.Event | None = None,
    ) -> chess.Move | None:
        """Search a private board copy and return a legal move.

        Cancellation is checked between simulations and during tree descent.
        A cancelled search still returns the most-visited move, or the highest
        prior legal move when no simulation finished.
        """

        if not isinstance(board, chess.Board):
            raise TypeError("board must be a chess.Board")

        started = time.perf_counter()
        root_board = board.copy(stack=True)
        terminal = self._terminal_value(root_board)
        legal_moves = list(root_board.legal_moves)
        if terminal is not None or not legal_moves:
            self.last_stats = SearchStats(
                simulations_completed=0,
                elapsed_seconds=time.perf_counter() - started,
                root_value=terminal if terminal is not None else 0.0,
                selected_move=None,
            )
            return None

        root = _Node(prior=1.0)
        initial_value = self._expand(root, root_board)
        self._add_root_noise(root)
        fallback_move = self._best_prior_move(root)

        simulations_completed = 0
        working_board = root_board.copy(stack=True)
        while simulations_completed < self.config.simulations:
            if self._is_cancelled(cancel_event):
                break

            node = root
            path = [root]
            pushed = 0
            aborted = False
            try:
                while node.expanded and node.children:
                    if self._is_cancelled(cancel_event):
                        aborted = True
                        break
                    move, node = self._select_child(node)
                    working_board.push(move)
                    pushed += 1
                    path.append(node)

                if aborted:
                    break

                leaf_value = self._terminal_value(working_board)
                if leaf_value is None:
                    leaf_value = self._expand(node, working_board)

                self._backup(path, leaf_value)
                simulations_completed += 1
            finally:
                for _ in range(pushed):
                    working_board.pop()

        selected_move = self._select_root_move(root, fallback_move)
        root_value = root.mean_value if root.visit_count else initial_value
        elapsed = time.perf_counter() - started
        self.last_stats = SearchStats(
            simulations_completed=simulations_completed,
            elapsed_seconds=elapsed,
            root_value=root_value,
            selected_move=selected_move,
            root_children=self._summarize_children(root),
        )
        return selected_move

    def _expand(self, node: _Node, board: chess.Board) -> float:
        """Evaluate a leaf and attach one normalized-prior child per move."""

        raw_policy, raw_value = self.evaluator.evaluate(board)
        value = self._safe_value(raw_value)
        legal_moves = list(board.legal_moves)
        priors = self._normalize_policy(raw_policy, legal_moves)
        node.children = {
            move: _Node(prior=prior) for move, prior in zip(legal_moves, priors)
        }
        node.expanded = True
        return value

    def _normalize_policy(
        self,
        raw_policy: dict[chess.Move, float],
        legal_moves: list[chess.Move],
    ) -> list[float]:
        """Sanitize evaluator output and apply policy temperature."""

        if not legal_moves:
            return []

        weights: list[float] = []
        for move in legal_moves:
            try:
                weight = float(raw_policy.get(move, 0.0))
            except (AttributeError, TypeError, ValueError, OverflowError):
                weight = 0.0
            weights.append(weight if math.isfinite(weight) and weight > 0.0 else 0.0)

        if not any(weights):
            probability = 1.0 / len(legal_moves)
            return [probability] * len(legal_moves)

        inverse_temperature = 1.0 / float(self.config.policy_temperature)
        log_weights = [
            math.log(weight) * inverse_temperature if weight > 0.0 else -math.inf
            for weight in weights
        ]
        largest = max(log_weights)
        scaled = [
            math.exp(log_weight - largest) if math.isfinite(log_weight) else 0.0
            for log_weight in log_weights
        ]
        total = math.fsum(scaled)
        return [weight / total for weight in scaled]

    def _add_root_noise(self, root: _Node) -> None:
        """Mix optional Dirichlet exploration noise into root priors."""

        fraction = float(self.config.root_noise_fraction)
        if fraction == 0.0 or not root.children:
            return

        alpha = float(self.config.root_dirichlet_alpha)
        samples = [
            self._rng.gammavariate(alpha, 1.0) for _ in range(len(root.children))
        ]
        total = math.fsum(samples)
        if total <= 0.0 or not math.isfinite(total):
            noise = [1.0 / len(samples)] * len(samples)
        else:
            noise = [sample / total for sample in samples]

        retained = 1.0 - fraction
        for child, noise_prior in zip(root.children.values(), noise):
            child.prior = retained * child.prior + fraction * noise_prior

        # Floating-point gamma normalization can be a few ulps away from one.
        prior_total = math.fsum(child.prior for child in root.children.values())
        for child in root.children.values():
            child.prior /= prior_total

    def _select_child(self, parent: _Node) -> tuple[chess.Move, _Node]:
        """Select the child maximizing Q + PUCT exploration bonus."""

        exploration_scale = self.config.exploration_rate(
            parent.visit_count
        ) * math.sqrt(parent.visit_count)

        def score(item: tuple[chess.Move, _Node]) -> tuple[float, float, str]:
            move, child = item
            # A child is the opponent's turn, so negate its mean value to put
            # exploitation back into the parent's perspective.
            q_value = -child.mean_value if child.visit_count else 0.0
            exploration = exploration_scale * child.prior / (1 + child.visit_count)
            # max() uses the UCI string only as a deterministic final tie-break.
            return q_value + exploration, child.prior, move.uci()

        return max(parent.children.items(), key=score)

    @staticmethod
    def _backup(path: list[_Node], leaf_value: float) -> None:
        """Back up a leaf value, alternating player perspective each ply."""

        value = leaf_value
        for node in reversed(path):
            node.record(value)
            value = -value

    def _select_root_move(
        self,
        root: _Node,
        fallback: chess.Move | None,
    ) -> chess.Move | None:
        """Choose from root visits using the configured move temperature."""

        if not root.children:
            return fallback

        visited = [
            (move, child) for move, child in root.children.items() if child.visit_count
        ]
        if not visited:
            return fallback

        temperature = float(self.config.temperature)
        if temperature == 0.0:
            return max(
                visited,
                key=lambda item: (item[1].visit_count, item[1].prior, item[0].uci()),
            )[0]

        inverse_temperature = 1.0 / temperature
        log_weights = [
            math.log(child.visit_count) * inverse_temperature for _, child in visited
        ]
        largest = max(log_weights)
        weights = [math.exp(weight - largest) for weight in log_weights]
        return self._weighted_choice([move for move, _ in visited], weights)

    def _weighted_choice(
        self,
        moves: list[chess.Move],
        weights: list[float],
    ) -> chess.Move:
        """Sample using the instance RNG, avoiding module-level random state."""

        total = math.fsum(weights)
        threshold = self._rng.random() * total
        cumulative = 0.0
        for move, weight in zip(moves, weights):
            cumulative += weight
            if threshold < cumulative:
                return move
        return moves[-1]

    @staticmethod
    def _best_prior_move(root: _Node) -> chess.Move | None:
        if not root.children:
            return None
        return max(
            root.children.items(),
            key=lambda item: (item[1].prior, item[0].uci()),
        )[0]

    @staticmethod
    def _safe_value(value: object) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(numeric):
            return 0.0
        return max(-1.0, min(1.0, numeric))

    @staticmethod
    def _terminal_value(board: chess.Board) -> float | None:
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return None
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0

    @staticmethod
    def _is_cancelled(cancel_event: threading.Event | None) -> bool:
        return cancel_event is not None and cancel_event.is_set()

    @staticmethod
    def _summarize_children(root: _Node) -> tuple[RootChildStats, ...]:
        total_visits = sum(child.visit_count for child in root.children.values())
        summaries = [
            RootChildStats(
                move=move,
                prior=child.prior,
                visits=child.visit_count,
                value=-child.mean_value if child.visit_count else 0.0,
                visit_fraction=(
                    child.visit_count / total_visits if total_visits else 0.0
                ),
            )
            for move, child in root.children.items()
        ]
        summaries.sort(key=lambda item: (-item.visits, -item.prior, item.move.uci()))
        return tuple(summaries)
