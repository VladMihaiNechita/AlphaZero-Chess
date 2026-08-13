"""Responsive Tkinter interface for a human-versus-agent chess game."""

from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import chess

from .agents import (
    AlphaZeroEvaluator,
    AlphaZeroNetwork,
    MCTSAgent,
    MoveAgent,
    SearchConfig,
)
from .game import ChessGame


PIECE_GLYPHS = {
    (chess.WHITE, chess.KING): "♔",
    (chess.WHITE, chess.QUEEN): "♕",
    (chess.WHITE, chess.ROOK): "♖",
    (chess.WHITE, chess.BISHOP): "♗",
    (chess.WHITE, chess.KNIGHT): "♘",
    (chess.WHITE, chess.PAWN): "♙",
    (chess.BLACK, chess.KING): "♚",
    (chess.BLACK, chess.QUEEN): "♛",
    (chess.BLACK, chess.ROOK): "♜",
    (chess.BLACK, chess.BISHOP): "♝",
    (chess.BLACK, chess.KNIGHT): "♞",
    (chess.BLACK, chess.PAWN): "♟",
}


class ChessApp:
    """Draw a chess board and translate mouse gestures into game moves."""

    BG = "#171b24"
    PANEL = "#222836"
    TEXT = "#f3f4f7"
    MUTED = "#aab2c2"
    ACCENT = "#66d0a8"
    LIGHT_SQUARE = "#d9e2e1"
    DARK_SQUARE = "#668e87"
    LAST_LIGHT = "#b8d77c"
    LAST_DARK = "#7eaa65"
    SELECTED = "#f3c969"
    CHECK = "#df6b6b"
    WHITE_PIECE = "#fffdf5"
    BLACK_PIECE = "#202633"

    AI_DELAY_MS = 300
    AI_POLL_MS = 25
    DEFAULT_SIMULATIONS = 800
    DRAG_THRESHOLD = 5

    def __init__(
        self,
        root: tk.Tk,
        game: ChessGame | None = None,
        agent: MoveAgent | None = None,
    ) -> None:
        self.root = root
        self.game = game if game is not None else ChessGame()
        self.agent = agent if agent is not None else self._default_agent()

        self.selected_square: int | None = None
        self._legal_moves: list[chess.Move] = []
        self._press_square: int | None = None
        self._selection_before_press: int | None = None
        self._pending_click_move: tuple[int, int] | None = None
        self._drag_source: int | None = None
        self._dragging = False
        self._press_xy = (0, 0)
        self._drag_xy = (0, 0)
        self._input_locked = False
        self._ai_job: str | None = None
        self._ai_future: Future[chess.Move | None] | None = None
        self._ai_cancel_event: threading.Event | None = None
        self._generation = 0
        self._last_search_summary = ""
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="chess-mcts",
        )
        self._closed = False

        self._board_x = 0.0
        self._board_y = 0.0
        self._board_size = 0.0
        self._square_size = 0.0

        self._configure_window()
        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        if not self.game.is_human_turn and not self.game.is_game_over:
            self._schedule_ai_move()

    @classmethod
    def _default_agent(cls) -> MCTSAgent:
        """Create the neural default without falling back to a heuristic.

        The CLI normally supplies a configured agent (and discovers the
        conventional checkpoint).  Direct ``ChessApp`` callers still receive
        the same full AlphaZero architecture, explicitly marked untrained
        because its freshly initialized weights have learned no chess yet.
        """

        evaluator = AlphaZeroEvaluator(model=AlphaZeroNetwork())
        agent = MCTSAgent(
            config=SearchConfig(simulations=cls.DEFAULT_SIMULATIONS),
            evaluator=evaluator,
        )
        agent.name = "AlphaZero MCTS (UNTRAINED)"
        return agent

    def _configure_window(self) -> None:
        self.root.title(f"Chess vs {self.agent.name}")
        self.root.configure(bg=self.BG)
        self.root.minsize(500, 590)

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("App.TFrame", background=self.BG)
        style.configure("Panel.TFrame", background=self.PANEL)
        style.configure(
            "New.TButton",
            background=self.ACCENT,
            foreground="#12211d",
            borderwidth=0,
            focusthickness=0,
            padding=(16, 9),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "New.TButton",
            background=[("active", "#82dfbc"), ("pressed", "#51b991")],
        )

    def _build_widgets(self) -> None:
        outer = ttk.Frame(self.root, style="App.TFrame", padding=(18, 14, 18, 14))
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)
        outer.columnconfigure(0, weight=1)

        header = ttk.Frame(outer, style="App.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        header.columnconfigure(0, weight=1)

        title = tk.Label(
            header,
            text=f"CHESS  /  {self.agent.name.upper()}",
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 15, "bold"),
            anchor="w",
        )
        title.grid(row=0, column=0, sticky="w")

        self.new_game_button = ttk.Button(
            header,
            text="New game",
            style="New.TButton",
            command=self.new_game,
            cursor="hand2",
        )
        self.new_game_button.grid(row=0, column=1, sticky="e")

        self.canvas = tk.Canvas(
            outer,
            bg=self.PANEL,
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
        )
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        info = ttk.Frame(outer, style="App.TFrame")
        info.grid(row=2, column=0, sticky="ew", pady=(11, 0))
        info.columnconfigure(0, weight=1)

        self.status_var = tk.StringVar()
        self.status_label = tk.Label(
            info,
            textvariable=self.status_var,
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        )
        self.status_label.grid(row=0, column=0, sticky="w")

        evaluator = getattr(self.agent, "evaluator", None)
        is_trained = getattr(evaluator, "is_trained", None)
        if is_trained is False:
            model_notice = "UNTRAINED neural network - random weights, not strong play"
            notice_color = self.CHECK
        elif is_trained is True:
            checkpoint = getattr(evaluator, "checkpoint_path", None)
            checkpoint_name = getattr(checkpoint, "name", None)
            model_notice = "Trained neural checkpoint loaded"
            if checkpoint_name:
                model_notice += f": {checkpoint_name}"
            notice_color = self.ACCENT
        else:
            model_notice = ""
            notice_color = self.MUTED

        self.model_notice_label = tk.Label(
            info,
            text=model_notice,
            bg=self.BG,
            fg=notice_color,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.model_notice_label.grid(row=1, column=0, sticky="w", pady=(3, 0))

        help_label = tk.Label(
            info,
            text="Click a piece, then its destination • or drag and drop",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        )
        help_label.grid(row=2, column=0, sticky="w", pady=(3, 0))

        self._piece_family = self._choose_piece_font()

    def _choose_piece_font(self) -> str:
        """Choose a locally installed font known to contain chess symbols."""

        try:
            installed = {name.casefold(): name for name in tkfont.families(self.root)}
        except tk.TclError:
            installed = {}
        for candidate in (
            "Segoe UI Symbol",
            "DejaVu Sans",
            "Arial Unicode MS",
            "Noto Sans Symbols 2",
            "FreeSerif",
        ):
            if candidate.casefold() in installed:
                return installed[candidate.casefold()]
        return "TkDefaultFont"

    def new_game(self) -> None:
        """Cancel pending work and restore the initial board."""

        self._cancel_ai_work()
        self.game.reset()
        self._input_locked = False
        self._last_search_summary = ""
        self._clear_interaction()
        self.refresh()
        if not self.game.is_human_turn and not self.game.is_game_over:
            self._schedule_ai_move()

    def close(self) -> None:
        """Cancel background work and close without waiting on the worker."""

        if self._closed:
            return
        self._closed = True
        self._cancel_ai_work()
        # Cancellation is cooperative.  Waiting here would freeze the window
        # while a search unwinds, so let the executor release it off-thread.
        self._executor.shutdown(wait=False, cancel_futures=True)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _cancel_ai_work(self) -> None:
        """Invalidate timers/results and cooperatively stop active search."""

        self._generation += 1
        if self._ai_job is not None:
            try:
                self.root.after_cancel(self._ai_job)
            except tk.TclError:
                pass
            self._ai_job = None
        if self._ai_cancel_event is not None:
            self._ai_cancel_event.set()
            self._ai_cancel_event = None
        if self._ai_future is not None:
            self._ai_future.cancel()
            self._ai_future = None

    def refresh(self) -> None:
        if self._closed:
            return
        if self._input_locked and not self.game.is_game_over:
            self.status_var.set(f"{self.agent.name} is thinking…")
            self.status_label.configure(fg=self.ACCENT)
        else:
            status = self.game.status_text()
            if self._last_search_summary:
                status = f"{status}  •  {self._last_search_summary}"
            self.status_var.set(status)
            self.status_label.configure(
                fg=self.CHECK if self.game.board.is_check() else self.TEXT
            )
        self._draw_board()

    def _on_canvas_resize(self, _event: tk.Event) -> None:
        self._draw_board()

    def _calculate_geometry(self) -> None:
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        label_space = max(17, min(width, height) * 0.035)
        available = max(8.0, min(width, height) - 2 * label_space - 8)
        self._square_size = available / 8.0
        self._board_size = self._square_size * 8
        self._board_x = (width - self._board_size) / 2
        self._board_y = (height - self._board_size) / 2

    def _draw_board(self) -> None:
        if not hasattr(self, "canvas"):
            return
        self._calculate_geometry()
        c = self.canvas
        c.delete("all")
        size = self._square_size
        if size <= 1:
            return

        last = self.game.last_move
        last_squares = (
            {last.from_square, last.to_square} if last is not None else set()
        )
        check_square = None
        if self.game.board.is_check():
            check_square = self.game.board.king(self.game.board.turn)

        for row in range(8):
            for col in range(8):
                square = chess.square(col, 7 - row)
                light = (row + col) % 2 == 0
                fill = self.LIGHT_SQUARE if light else self.DARK_SQUARE
                if square in last_squares:
                    fill = self.LAST_LIGHT if light else self.LAST_DARK
                if square == check_square:
                    fill = self.CHECK
                if square == self.selected_square:
                    fill = self.SELECTED
                x1 = self._board_x + col * size
                y1 = self._board_y + row * size
                c.create_rectangle(
                    x1,
                    y1,
                    x1 + size + 1,
                    y1 + size + 1,
                    fill=fill,
                    outline="",
                )

        self._draw_coordinates()
        self._draw_legal_destinations()

        for square, piece in self.game.board.piece_map().items():
            if self._dragging and square == self._drag_source:
                continue
            self._draw_piece(square, piece)

        if self._dragging and self._drag_source is not None:
            piece = self.game.board.piece_at(self._drag_source)
            if piece is not None:
                self._draw_piece_at(self._drag_xy[0], self._drag_xy[1], piece, ghost=True)

        c.create_rectangle(
            self._board_x,
            self._board_y,
            self._board_x + self._board_size,
            self._board_y + self._board_size,
            outline="#10141c",
            width=max(1, int(size * 0.025)),
        )

    def _draw_coordinates(self) -> None:
        c = self.canvas
        size = self._square_size
        label_size = max(8, min(11, int(size * 0.19)))
        font = ("Segoe UI", label_size, "bold")
        for col, file_name in enumerate("abcdefgh"):
            x = self._board_x + (col + 0.5) * size
            c.create_text(
                x,
                self._board_y + self._board_size + max(9, size * 0.17),
                text=file_name,
                fill=self.MUTED,
                font=font,
            )
        for row in range(8):
            y = self._board_y + (row + 0.5) * size
            c.create_text(
                self._board_x - max(9, size * 0.17),
                y,
                text=str(8 - row),
                fill=self.MUTED,
                font=font,
            )

    def _draw_legal_destinations(self) -> None:
        destinations = {move.to_square for move in self._legal_moves}
        for square in destinations:
            col = chess.square_file(square)
            row = 7 - chess.square_rank(square)
            cx = self._board_x + (col + 0.5) * self._square_size
            cy = self._board_y + (row + 0.5) * self._square_size
            occupied = self.game.board.piece_at(square) is not None
            if occupied:
                radius = self._square_size * 0.39
                self.canvas.create_oval(
                    cx - radius,
                    cy - radius,
                    cx + radius,
                    cy + radius,
                    outline=self.ACCENT,
                    width=max(3, int(self._square_size * 0.065)),
                )
            else:
                radius = max(4, self._square_size * 0.105)
                self.canvas.create_oval(
                    cx - radius,
                    cy - radius,
                    cx + radius,
                    cy + radius,
                    fill=self.ACCENT,
                    outline="",
                )

    def _draw_piece(self, square: int, piece: chess.Piece) -> None:
        col = chess.square_file(square)
        row = 7 - chess.square_rank(square)
        x = self._board_x + (col + 0.5) * self._square_size
        y = self._board_y + (row + 0.5) * self._square_size
        self._draw_piece_at(x, y, piece)

    def _draw_piece_at(
        self,
        x: float,
        y: float,
        piece: chess.Piece,
        *,
        ghost: bool = False,
    ) -> None:
        glyph = PIECE_GLYPHS[(piece.color, piece.piece_type)]
        font_size = max(12, int(self._square_size * 0.68))
        piece_font = (self._piece_family, font_size)
        if piece.color == chess.WHITE:
            # A small dark underlay keeps the outlined white symbols readable.
            self.canvas.create_text(
                x + max(1, self._square_size * 0.018),
                y + max(1, self._square_size * 0.025),
                text=glyph,
                font=piece_font,
                fill="#35404b",
            )
            color = self.WHITE_PIECE
        else:
            color = self.BLACK_PIECE
        self.canvas.create_text(x, y, text=glyph, font=piece_font, fill=color)
        if ghost:
            radius = self._square_size * 0.42
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                outline=self.ACCENT,
                width=2,
            )

    def _event_square(self, x: float, y: float) -> int | None:
        if not (
            self._board_x <= x < self._board_x + self._board_size
            and self._board_y <= y < self._board_y + self._board_size
        ):
            return None
        col = int((x - self._board_x) / self._square_size)
        row = int((y - self._board_y) / self._square_size)
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        return chess.square(col, 7 - row)

    def _can_accept_input(self) -> bool:
        return (
            not self._input_locked
            and not self.game.is_game_over
            and self.game.is_human_turn
        )

    def _on_press(self, event: tk.Event) -> None:
        if not self._can_accept_input():
            return
        square = self._event_square(event.x, event.y)
        self._press_square = square
        self._selection_before_press = self.selected_square
        self._pending_click_move = None
        self._drag_source = None
        self._dragging = False
        self._press_xy = (event.x, event.y)
        self._drag_xy = (event.x, event.y)

        if square is None:
            self._clear_selection()
            self.refresh()
            return

        piece = self.game.board.piece_at(square)
        if piece is not None and piece.color == self.game.human_color:
            self._select_square(square)
            self._drag_source = square
        elif self.selected_square is not None:
            self._pending_click_move = (self.selected_square, square)
        self.refresh()

    def _on_motion(self, event: tk.Event) -> None:
        if not self._can_accept_input() or self._drag_source is None:
            return
        dx = event.x - self._press_xy[0]
        dy = event.y - self._press_xy[1]
        if not self._dragging and dx * dx + dy * dy >= self.DRAG_THRESHOLD**2:
            self._dragging = True
        if self._dragging:
            self._drag_xy = (event.x, event.y)
            self._draw_board()

    def _on_release(self, event: tk.Event) -> None:
        if not self._can_accept_input():
            self._reset_pointer_state()
            return

        destination = self._event_square(event.x, event.y)
        source: int | None = None
        if self._dragging:
            source = self._drag_source
        elif self._pending_click_move is not None:
            source, destination = self._pending_click_move
        elif (
            self._selection_before_press is not None
            and self._press_square == self._selection_before_press
            and destination == self._selection_before_press
        ):
            # Clicking an already selected piece a second time deselects it.
            self._clear_selection()

        self._reset_pointer_state()
        if source is not None and destination is not None and source != destination:
            self._attempt_move(source, destination)
        else:
            self.refresh()

    def _select_square(self, square: int) -> None:
        self.selected_square = square
        self._legal_moves = self.game.legal_moves_from(square)

    def _clear_selection(self) -> None:
        self.selected_square = None
        self._legal_moves = []

    def _reset_pointer_state(self) -> None:
        self._press_square = None
        self._selection_before_press = None
        self._pending_click_move = None
        self._drag_source = None
        self._dragging = False

    def _clear_interaction(self) -> None:
        self._clear_selection()
        self._reset_pointer_state()

    def _attempt_move(self, source: int, destination: int) -> None:
        options = self.game.promotion_options(source, destination)
        promotion = self._choose_promotion(options) if options else None
        if options and promotion is None:
            self._select_square(source)
            self.refresh()
            return

        move = self.game.apply_human_move(source, destination, promotion)
        if move is None:
            piece = self.game.board.piece_at(destination)
            if piece is not None and piece.color == self.game.human_color:
                self._select_square(destination)
            else:
                self._select_square(source)
            self.refresh()
            return

        self._clear_interaction()
        self.refresh()
        self._schedule_ai_move()

    def _choose_promotion(self, options: tuple[int, ...]) -> int | None:
        """Show a modal chooser and return the requested promotion type."""

        choice: list[int | None] = [None]
        dialog = tk.Toplevel(self.root)
        dialog.title("Choose promotion")
        dialog.configure(bg=self.PANEL)
        dialog.resizable(False, False)
        dialog.transient(self.root)

        tk.Label(
            dialog,
            text="Promote pawn to",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Segoe UI", 12, "bold"),
            padx=18,
            pady=13,
        ).pack()
        buttons = tk.Frame(dialog, bg=self.PANEL, padx=13, pady=8)
        buttons.pack()

        def select(piece_type: int) -> None:
            choice[0] = piece_type
            dialog.destroy()

        for piece_type in options:
            glyph = PIECE_GLYPHS[(self.game.human_color, piece_type)]
            button = tk.Button(
                buttons,
                text=glyph,
                command=lambda p=piece_type: select(p),
                font=(self._piece_family, 27),
                bg=self.LIGHT_SQUARE,
                fg=self.BLACK_PIECE,
                activebackground=self.ACCENT,
                relief="flat",
                borderwidth=0,
                width=2,
                cursor="hand2",
            )
            button.pack(side="left", padx=4, pady=(0, 8))

        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_height()) // 2
        dialog.geometry(f"+{max(0, x)}+{max(0, y)}")
        dialog.grab_set()
        self.root.wait_window(dialog)
        return choice[0]

    def _schedule_ai_move(self) -> None:
        """Render thinking state, then start search after a short UI delay."""

        if self._closed or self.game.is_game_over or self.game.is_human_turn:
            self._input_locked = False
            self.refresh()
            return
        if self._ai_job is not None or self._ai_future is not None:
            return
        self._input_locked = True
        self.refresh()
        self._ai_job = self.root.after(self.AI_DELAY_MS, self._play_ai_move)

    def _play_ai_move(self) -> None:
        """Submit the current position to the single background worker."""

        self._ai_job = None
        if self._closed:
            return
        if self.game.is_game_over or self.game.is_human_turn:
            self._input_locked = False
            self.refresh()
            return

        generation = self._generation
        expected_position = self._position_signature(self.game.board)
        search_board = self.game.board.copy(stack=True)
        cancel_event = threading.Event()
        self._ai_cancel_event = cancel_event
        try:
            future = self._executor.submit(
                self.agent.choose_move,
                search_board,
                cancel_event=cancel_event,
            )
        except RuntimeError:
            # The executor can only be unavailable during application teardown.
            self._input_locked = False
            return

        self._ai_future = future
        self._schedule_ai_poll(future, generation, expected_position)

    def _schedule_ai_poll(
        self,
        future: Future[chess.Move | None],
        generation: int,
        expected_position: tuple[str, tuple[chess.Move, ...]],
    ) -> None:
        """Arrange a non-blocking result check on Tk's event loop."""

        if self._closed or generation != self._generation:
            return
        self._ai_job = self.root.after(
            self.AI_POLL_MS,
            lambda: self._poll_ai_move(future, generation, expected_position),
        )

    def _poll_ai_move(
        self,
        future: Future[chess.Move | None],
        generation: int,
        expected_position: tuple[str, tuple[chess.Move, ...]],
    ) -> None:
        """Apply a completed search result, exclusively on the Tk thread."""

        self._ai_job = None
        if self._closed or generation != self._generation:
            return
        if not future.done():
            self._schedule_ai_poll(future, generation, expected_position)
            return

        if self._ai_future is future:
            self._ai_future = None
            self._ai_cancel_event = None

        try:
            move = future.result()
        except CancelledError:
            return
        except Exception as exc:  # Keep an agent failure from crashing Tk.
            self._input_locked = False
            self._last_search_summary = f"{self.agent.name} search failed: {exc}"
            self.refresh()
            return

        # A reset or any other position change invalidates the result even if
        # the agent happened to return a legal move for the replacement board.
        if (
            generation != self._generation
            or self._position_signature(self.game.board) != expected_position
        ):
            self._input_locked = False
            self.refresh()
            return

        self._last_search_summary = self._format_search_summary()
        if move is not None:
            self.game.apply_agent_move(move)
        self._input_locked = False
        self._clear_interaction()
        self.refresh()

    def _format_search_summary(self) -> str:
        """Return compact completed-search statistics when available."""

        stats = getattr(self.agent, "last_stats", None)
        if stats is None:
            return ""
        simulations = getattr(stats, "simulations", None)
        elapsed = getattr(stats, "elapsed_seconds", None)
        if simulations is None or elapsed is None:
            return ""
        try:
            return (
                f"{self.agent.name}: {int(simulations):,} simulations "
                f"in {float(elapsed):.2f}s"
            )
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _position_signature(
        board: chess.Board,
    ) -> tuple[str, tuple[chess.Move, ...]]:
        """Identify both the visible position and history used for draw rules."""

        return board.fen(), tuple(board.move_stack)


# A descriptive alias is convenient for callers that prefer the longer name.
ChessGameUI = ChessApp
