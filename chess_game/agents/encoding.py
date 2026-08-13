"""AlphaZero's chess position and action representations.

The representation follows Tables S1 and S2 of Silver et al., *A general
reinforcement learning algorithm that masters chess, shogi, and Go through
self-play*:

* A position is a channel-first ``[119, 8, 8]`` tensor.  The first 112
  planes contain eight positions (most recent first), with 14 planes each:
  six P1 piece planes, six P2 piece planes, and indicators for twofold and
  threefold repetition.  The last seven constant planes contain P1's colour,
  full-move number, P1 kingside/queenside castling rights, P2
  kingside/queenside castling rights, and the no-progress (half-move) count.
* An action is an index into a source-major ``[8, 8, 73]`` array.  The 73
  move planes are 56 queen-like rays, eight knight jumps, and nine pawn
  underpromotions.  This gives 4,672 policy logits.

P1 is always the player to move.  When Black is to move, every position and
move is rotated by 180 degrees and the colour-relative piece planes are
swapped.  Consequently P1's pawns always advance toward increasing tensor
row indices.  Tensor row zero is P1's home rank and tensor column zero is the
leftmost file from P1's rotated perspective.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import chess
import torch


BOARD_SIZE = 8
HISTORY_LENGTH = 8
# Store this string in checkpoints and replay metadata.  Change it whenever a
# plane order, orientation, history order, or action-ID convention changes.
ENCODING_SCHEMA_VERSION = "az-chess-119x8x8-rot180-current-first-action-v1"
PIECE_PLANES = 6
REPETITION_PLANES = 2
PLANES_PER_POSITION = 2 * PIECE_PLANES + REPETITION_PLANES
AUXILIARY_PLANES = 7
INPUT_PLANES = HISTORY_LENGTH * PLANES_PER_POSITION + AUXILIARY_PLANES

QUEEN_MOVE_PLANES = 56
KNIGHT_MOVE_PLANES = 8
UNDERPROMOTION_PLANES = 9
ACTION_PLANES = QUEEN_MOVE_PLANES + KNIGHT_MOVE_PLANES + UNDERPROMOTION_PLANES
ACTION_SIZE = BOARD_SIZE * BOARD_SIZE * ACTION_PLANES

# Piece planes follow python-chess's piece-type numbering: P, N, B, R, Q, K.
PIECE_TYPES: tuple[chess.PieceType, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)

# Deltas are (rank, file) in the canonical P1 coordinate system.  These are
# the paper's clockwise relative compass directions N, NE, E, SE, S, SW, W,
# NW, with seven distance planes per direction.
QUEEN_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (+1, 0),
    (+1, +1),
    (0, +1),
    (-1, +1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (+1, -1),
)

# Clockwise knight jumps, beginning with north-northeast.
KNIGHT_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (+2, +1),
    (+1, +2),
    (-1, +2),
    (-2, +1),
    (-2, -1),
    (-1, -2),
    (+1, -2),
    (+2, -1),
)

# Underpromotion planes are direction-major: left, straight, right; within
# each direction the target pieces are knight, bishop, rook.
UNDERPROMOTION_FILE_DELTAS: tuple[int, ...] = (-1, 0, +1)
UNDERPROMOTION_PIECES: tuple[chess.PieceType, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
)

_QUEEN_DIRECTION_TO_INDEX = {
    direction: index for index, direction in enumerate(QUEEN_DIRECTIONS)
}
_KNIGHT_DIRECTION_TO_INDEX = {
    direction: index for index, direction in enumerate(KNIGHT_DIRECTIONS)
}
_UNDERPROMOTION_DIRECTION_TO_INDEX = {
    delta: index for index, delta in enumerate(UNDERPROMOTION_FILE_DELTAS)
}
_UNDERPROMOTION_PIECE_TO_INDEX = {
    piece: index for index, piece in enumerate(UNDERPROMOTION_PIECES)
}


def _require_board(board: chess.Board) -> None:
    if not isinstance(board, chess.Board):
        raise TypeError("board must be a chess.Board")


def _rotate_square(square: chess.Square) -> chess.Square:
    """Rotate a square 180 degrees (a1 <-> h8)."""

    return chess.Square(63 - square)


def _canonical_move(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Return ``move`` in the side-to-move coordinate system."""

    if turn == chess.WHITE:
        return move
    return chess.Move(
        _rotate_square(move.from_square),
        _rotate_square(move.to_square),
        promotion=move.promotion,
        drop=move.drop,
    )


def _derive_history(board: chess.Board) -> list[chess.Board]:
    """Recover the current and seven preceding positions from the move stack."""

    working = board.copy(stack=True)
    positions: list[chess.Board] = []
    for _ in range(HISTORY_LENGTH):
        positions.append(working.copy(stack=True))
        if not working.move_stack:
            break
        working.pop()
    return positions


def encode_board(
    board: chess.Board,
    *,
    history: Sequence[chess.Board] | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Encode a position as an AlphaZero ``[119, 8, 8]`` tensor.

    ``history`` may supply preceding positions in newest-to-oldest order and
    must *not* include ``board`` itself.  If omitted, up to seven positions are
    reconstructed from ``board.move_stack``.  Supplying boards that retain
    their move stacks is important because repetition flags are historical,
    not derivable from FEN alone.  Missing history slots remain all zero.

    All eight positions use the current ``board.turn`` as P1, rather than the
    player who happened to be on move in a historical position.
    """

    _require_board(board)
    if history is None:
        positions = _derive_history(board)
    else:
        if isinstance(history, (str, bytes)):
            raise TypeError("history must be a sequence of chess.Board objects")
        positions = [board]
        for position in history[: HISTORY_LENGTH - 1]:
            if not isinstance(position, chess.Board):
                raise TypeError("every history position must be a chess.Board")
            positions.append(position)

    encoded = torch.zeros(
        (INPUT_PLANES, BOARD_SIZE, BOARD_SIZE),
        dtype=dtype,
        device=device,
    )
    perspective = board.turn

    for history_index, position in enumerate(positions[:HISTORY_LENGTH]):
        plane_base = history_index * PLANES_PER_POSITION
        for square, piece in position.piece_map().items():
            canonical_square = (
                square if perspective == chess.WHITE else _rotate_square(square)
            )
            rank = chess.square_rank(canonical_square)
            file_index = chess.square_file(canonical_square)
            owner_offset = 0 if piece.color == perspective else PIECE_PLANES
            piece_offset = piece.piece_type - 1
            encoded[plane_base + owner_offset + piece_offset, rank, file_index] = 1

        if position.is_repetition(2):
            encoded[plane_base + 12].fill_(1)
        if position.is_repetition(3):
            encoded[plane_base + 13].fill_(1)

    auxiliary_base = HISTORY_LENGTH * PLANES_PER_POSITION
    encoded[auxiliary_base].fill_(int(board.turn == chess.WHITE))
    encoded[auxiliary_base + 1].fill_(board.fullmove_number)
    encoded[auxiliary_base + 2].fill_(
        int(board.has_kingside_castling_rights(perspective))
    )
    encoded[auxiliary_base + 3].fill_(
        int(board.has_queenside_castling_rights(perspective))
    )
    encoded[auxiliary_base + 4].fill_(
        int(board.has_kingside_castling_rights(not perspective))
    )
    encoded[auxiliary_base + 5].fill_(
        int(board.has_queenside_castling_rights(not perspective))
    )
    encoded[auxiliary_base + 6].fill_(board.halfmove_clock)
    return encoded


def _pack_action(from_square: chess.Square, move_type: int) -> int:
    rank = chess.square_rank(from_square)
    file_index = chess.square_file(from_square)
    return (rank * BOARD_SIZE + file_index) * ACTION_PLANES + move_type


def _unpack_action(action: int) -> tuple[chess.Square, int]:
    if isinstance(action, bool) or not isinstance(action, int):
        raise TypeError("action must be an integer")
    if not 0 <= action < ACTION_SIZE:
        raise ValueError(f"action must be in [0, {ACTION_SIZE})")
    source_index, move_type = divmod(action, ACTION_PLANES)
    rank, file_index = divmod(source_index, BOARD_SIZE)
    return chess.square(file_index, rank), move_type


def encode_move(board: chess.Board, move: chess.Move) -> int:
    """Encode a legal move as an integer in ``[0, 4672)``.

    Queen promotions share the appropriate queen-ray plane.  Knight, bishop,
    and rook underpromotions use the final nine planes.  Castling and en
    passant require no special action planes: their king/pawn displacement is
    already represented by a queen ray.
    """

    _require_board(board)
    if not isinstance(move, chess.Move):
        raise TypeError("move must be a chess.Move")
    if move not in board.legal_moves:
        raise ValueError(f"{move.uci()} is not legal in the supplied position")

    canonical = _canonical_move(move, board.turn)
    from_rank = chess.square_rank(canonical.from_square)
    from_file = chess.square_file(canonical.from_square)
    to_rank = chess.square_rank(canonical.to_square)
    to_file = chess.square_file(canonical.to_square)
    delta_rank = to_rank - from_rank
    delta_file = to_file - from_file

    if canonical.promotion in UNDERPROMOTION_PIECES:
        try:
            direction_index = _UNDERPROMOTION_DIRECTION_TO_INDEX[delta_file]
            promotion_index = _UNDERPROMOTION_PIECE_TO_INDEX[canonical.promotion]
        except KeyError as error:  # Defensive: legal chess moves cannot reach here.
            raise ValueError(f"cannot encode underpromotion {move.uci()}") from error
        if from_rank != 6 or to_rank != 7:
            raise ValueError(f"cannot encode underpromotion {move.uci()}")
        move_type = (
            QUEEN_MOVE_PLANES
            + KNIGHT_MOVE_PLANES
            + direction_index * len(UNDERPROMOTION_PIECES)
            + promotion_index
        )
        return _pack_action(canonical.from_square, move_type)

    knight_index = _KNIGHT_DIRECTION_TO_INDEX.get((delta_rank, delta_file))
    if knight_index is not None and canonical.promotion is None:
        return _pack_action(
            canonical.from_square,
            QUEEN_MOVE_PLANES + knight_index,
        )

    is_straight = delta_rank == 0 or delta_file == 0
    is_diagonal = abs(delta_rank) == abs(delta_file)
    distance = max(abs(delta_rank), abs(delta_file))
    if (
        (is_straight or is_diagonal)
        and 1 <= distance <= 7
        and canonical.promotion in (None, chess.QUEEN)
    ):
        unit_delta = (delta_rank // distance, delta_file // distance)
        direction_index = _QUEEN_DIRECTION_TO_INDEX.get(unit_delta)
        if direction_index is not None:
            move_type = direction_index * 7 + (distance - 1)
            return _pack_action(canonical.from_square, move_type)

    raise ValueError(f"cannot encode legal move {move.uci()}")


def decode_move(board: chess.Board, action: int) -> chess.Move:
    """Decode ``action`` to a legal move in ``board``.

    Indices whose destination lies off-board or whose represented move is not
    legal in the supplied position raise :class:`ValueError`.  This makes the
    function an exact inverse of :func:`encode_move` over the current legal
    action set.
    """

    _require_board(board)
    canonical_from, move_type = _unpack_action(action)
    from_rank = chess.square_rank(canonical_from)
    from_file = chess.square_file(canonical_from)
    promotion: chess.PieceType | None = None

    if move_type < QUEEN_MOVE_PLANES:
        direction_index, distance_index = divmod(move_type, 7)
        delta_rank, delta_file = QUEEN_DIRECTIONS[direction_index]
        distance = distance_index + 1
        to_rank = from_rank + delta_rank * distance
        to_file = from_file + delta_file * distance
    elif move_type < QUEEN_MOVE_PLANES + KNIGHT_MOVE_PLANES:
        knight_index = move_type - QUEEN_MOVE_PLANES
        delta_rank, delta_file = KNIGHT_DIRECTIONS[knight_index]
        to_rank = from_rank + delta_rank
        to_file = from_file + delta_file
    else:
        underpromotion_index = (
            move_type - QUEEN_MOVE_PLANES - KNIGHT_MOVE_PLANES
        )
        direction_index, promotion_index = divmod(
            underpromotion_index,
            len(UNDERPROMOTION_PIECES),
        )
        to_rank = from_rank + 1
        to_file = from_file + UNDERPROMOTION_FILE_DELTAS[direction_index]
        promotion = UNDERPROMOTION_PIECES[promotion_index]

    if not (0 <= to_rank < BOARD_SIZE and 0 <= to_file < BOARD_SIZE):
        raise ValueError(f"action {action} points outside the board")

    canonical = chess.Move(
        canonical_from,
        chess.square(to_file, to_rank),
        promotion=promotion,
    )
    move = _canonical_move(canonical, board.turn)

    # Promotion to a queen is implicit in a queen-style action plane.
    if move_type < QUEEN_MOVE_PLANES:
        moving_piece = board.piece_at(move.from_square)
        promotion_rank = 7 if board.turn == chess.WHITE else 0
        if (
            moving_piece is not None
            and moving_piece.piece_type == chess.PAWN
            and chess.square_rank(move.to_square) == promotion_rank
        ):
            move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)

    if move not in board.legal_moves:
        raise ValueError(f"action {action} does not represent a legal move")
    return move


def legal_move_indices(board: chess.Board) -> tuple[int, ...]:
    """Return the encoded indices of all legal moves in generator order."""

    _require_board(board)
    return tuple(encode_move(board, move) for move in board.legal_moves)


def legal_move_mask(
    board: chess.Board,
    *,
    dtype: torch.dtype = torch.bool,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a length-4,672 tensor that is nonzero exactly for legal moves."""

    indices = legal_move_indices(board)
    mask = torch.zeros(ACTION_SIZE, dtype=dtype, device=device)
    if indices:
        mask[torch.tensor(indices, dtype=torch.long, device=mask.device)] = 1
    return mask


def flatten_policy_logits(logits: torch.Tensor) -> torch.Tensor:
    """Convert supported policy layouts to the source-major action vector.

    Accepted shapes are ``[4672]``, the paper layout ``[8, 8, 73]``, and a
    PyTorch convolution layout ``[73, 8, 8]``.  The latter is permuted before
    flattening; directly flattening it would silently use a different action
    index convention.
    """

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if tuple(logits.shape) == (ACTION_SIZE,):
        return logits
    if tuple(logits.shape) == (BOARD_SIZE, BOARD_SIZE, ACTION_PLANES):
        return logits.reshape(ACTION_SIZE)
    if tuple(logits.shape) == (ACTION_PLANES, BOARD_SIZE, BOARD_SIZE):
        return logits.permute(1, 2, 0).contiguous().reshape(ACTION_SIZE)
    raise ValueError(
        "policy logits must have shape [4672], [8, 8, 73], or [73, 8, 8]"
    )


def policy_logits_to_move_probabilities(
    board: chess.Board,
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> dict[chess.Move, float]:
    """Mask and softmax policy logits into a legal ``move -> probability`` map."""

    _require_board(board)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a positive finite number")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a positive finite number")

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return {}

    vector = flatten_policy_logits(logits)
    indices = [encode_move(board, move) for move in legal_moves]
    index_tensor = torch.tensor(indices, dtype=torch.long, device=vector.device)
    selected = vector.index_select(0, index_tensor)
    if not selected.is_floating_point():
        selected = selected.to(torch.float32)
    selected = torch.nan_to_num(
        selected / temperature,
        nan=-1.0e9,
        posinf=1.0e9,
        neginf=-1.0e9,
    )
    probabilities = torch.softmax(selected, dim=0).detach().cpu().tolist()
    return dict(zip(legal_moves, probabilities))


def move_probabilities_to_tensor(
    board: chess.Board,
    probabilities: Mapping[chess.Move, float],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Scatter a sparse legal move distribution into a length-4,672 tensor.

    Values are copied as supplied rather than normalized, which also makes the
    helper suitable for integer MCTS visit counts.  Every key must be legal in
    ``board`` and every value must be finite and non-negative.
    """

    _require_board(board)
    if not isinstance(probabilities, Mapping):
        raise TypeError("probabilities must be a mapping from moves to numbers")

    policy = torch.zeros(ACTION_SIZE, dtype=dtype, device=device)
    for move, probability in probabilities.items():
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise TypeError("policy values must be finite non-negative numbers")
        value = float(probability)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("policy values must be finite and non-negative")
        policy[encode_move(board, move)] = value
    return policy


__all__ = [
    "ACTION_PLANES",
    "ACTION_SIZE",
    "AUXILIARY_PLANES",
    "BOARD_SIZE",
    "ENCODING_SCHEMA_VERSION",
    "HISTORY_LENGTH",
    "INPUT_PLANES",
    "KNIGHT_DIRECTIONS",
    "KNIGHT_MOVE_PLANES",
    "PIECE_PLANES",
    "PIECE_TYPES",
    "PLANES_PER_POSITION",
    "QUEEN_DIRECTIONS",
    "QUEEN_MOVE_PLANES",
    "REPETITION_PLANES",
    "UNDERPROMOTION_FILE_DELTAS",
    "UNDERPROMOTION_PIECES",
    "UNDERPROMOTION_PLANES",
    "decode_move",
    "encode_board",
    "encode_move",
    "flatten_policy_logits",
    "legal_move_indices",
    "legal_move_mask",
    "move_probabilities_to_tensor",
    "policy_logits_to_move_probabilities",
]
