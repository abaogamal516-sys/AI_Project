"""Tkinter graphical interface for the Hashiwokakero solver."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .backtracking import solve_backtracking
from .genetic import (
    CROSSOVER_KINDS,
    MUTATION_KINDS,
    SELECTION_METHODS,
    SURVIVOR_METHODS,
    run_ga,
)
from .memetic import LEARNING_MODES, LS_STRATEGIES, run_ma
from .puzzle import Puzzle, generate_puzzle

PUZZLE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "puzzles"
)

BG = "#fafafa"
DOT = "#d0d0d0"
ISLAND_FILL = {"ok": "#c8f0c8", "short": "#ffe0b2", "over": "#ffb3b3", "idle": "#ffffff"}
ISLAND_EDGE = "#333333"
SELECT_OUTLINE = "#1f4e79"
BRIDGE = "#1f4e79"
BRIDGE_BAD = "#d62728"

SPEED_DELAYS = {
    "Instant": 0.0,
    "Fast": 0.015,
    "Medium": 0.06,
    "Slow": 0.18,
}


def island_state(puzzle: Puzzle, solution, island_id: int) -> str:
    """Return 'idle', 'ok', 'short', or 'over' for an island under the given solution."""
    if solution is None:
        return "idle"
    deg = puzzle.degrees(solution)[island_id]
    need = puzzle.required[island_id]
    return "ok" if deg == need else ("short" if deg < need else "over")


def bridge_lines(puzzle: Puzzle, solution, cell: float, radius: float):
    """Compute (x1, y1, x2, y2, is_crossing) segments for all built bridges."""
    if solution is None:
        return []
    crossing_edges = set()
    for a, b in puzzle.crossings:
        if solution[a] and solution[b]:
            crossing_edges.update((a, b))

    lines = []
    for e, count in enumerate(solution):
        if not count:
            continue
        ia, ib = (puzzle.islands[i] for i in puzzle.edges[e])
        x1, y1 = (ia.col + 0.5) * cell, (ia.row + 0.5) * cell
        x2, y2 = (ib.col + 0.5) * cell, (ib.row + 0.5) * cell
        horizontal = ia.row == ib.row
        gap = cell * 0.08
        offsets = [0.0] if count == 1 else [-gap, gap]
        for off in offsets:
            if horizontal:
                sx, ex = min(x1, x2) + radius, max(x1, x2) - radius
                lines.append((sx, y1 + off, ex, y1 + off, e in crossing_edges))
            else:
                sy, ey = min(y1, y2) + radius, max(y1, y2) - radius
                lines.append((x1 + off, sy, x1 + off, ey, e in crossing_edges))
    return lines


def cell_at(x: float, y: float, cell: float, rows: int, cols: int):
    """Map canvas pixel coordinates to a (row, col) grid cell, or None if out of bounds."""
    if cell <= 0 or x < 0 or y < 0:
        return None
    c, r = int(x // cell), int(y // cell)
    return (r, c) if 0 <= r < rows and 0 <= c < cols else None


class _StopRequested(Exception):
    pass


class App:
    """Interactive Tkinter application for editing, solving, and visualizing Hashiwokakero."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Hashiwokakero (Bridges) Solver - Backtracking / GA / MA")
        root.geometry("1260x820")
        root.minsize(1040, 700)

        self.rows, self.cols = 8, 8
        self.cells: dict[tuple[int, int], int] = {}
        self.selected_cell: tuple[int, int] | None = None
        self.puzzle: Puzzle | None = None
        self.solution: list[int] | None = None
        self.history: list[int] = []
        self.avg_history: list[float] = []
        self.cell = 40.0
        self.ox = 0.0
        self.oy = 0.0

        self.queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()

        self._build_widgets()
        self._load_builtin_list()
        if "easy.txt" in self.puzzle_box["values"]:
            self.puzzle_box.set("easy.txt")
            self.load_builtin()
        else:
            self.new_grid()
        self.root.after(100, self._poll_queue)

    def _build_widgets(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            left, bg=BG, highlightthickness=1, highlightbackground="#bbb", takefocus=1
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", lambda e: self._edit_click(e, +1))
        self.canvas.bind("<Button-3>", lambda e: self._edit_click(e, 0))
        self.canvas.bind("<Button-2>", lambda e: self._edit_click(e, 0))
        self.canvas.bind("<Key>", self._on_canvas_key)

        legend_bar = ttk.Frame(left, padding=(4, 5, 4, 0))
        legend_bar.grid(row=1, column=0, sticky="ew")
        self._add_legend_swatch(legend_bar, ISLAND_FILL["ok"], "Satisfied")
        self._add_legend_swatch(legend_bar, ISLAND_FILL["short"], "Under-connected")
        self._add_legend_swatch(legend_bar, ISLAND_FILL["over"], "Over-connected")
        self._add_legend_swatch(legend_bar, BRIDGE_BAD, "Crossing", is_line=True)
        self.violations_var = tk.StringVar(
            value="Capacity: - | Crossings: - | Components: -"
        )
        ttk.Label(
            legend_bar,
            textvariable=self.violations_var,
            font=("Segoe UI", 9, "bold"),
            foreground="#1f4e79",
        ).pack(side="right", padx=(8, 2))

        side = ttk.Frame(main, padding=(10, 0, 0, 0))
        side.grid(row=0, column=1, sticky="ns")

        box = ttk.LabelFrame(side, text="1. Puzzle", padding=6)
        box.pack(fill="x", pady=(0, 5))
        self.puzzle_box = ttk.Combobox(box, state="readonly", width=22)
        self.puzzle_box.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(box, text="Load", command=self.load_builtin).grid(
            row=0, column=2, padx=(4, 0), sticky="ew"
        )
        ttk.Button(box, text="Open file...", command=self.open_file).grid(
            row=1, column=0, sticky="ew", pady=3
        )
        ttk.Button(box, text="Save puzzle...", command=self.save_file).grid(
            row=1, column=1, columnspan=2, sticky="ew", pady=3, padx=(4, 0)
        )

        self.rows_var = tk.StringVar(value="8")
        self.cols_var = tk.StringVar(value="8")
        self.islands_var = tk.StringVar(value="14")
        ttk.Label(box, text="Rows").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(box, from_=2, to=30, width=5, textvariable=self.rows_var).grid(
            row=2, column=1, sticky="w"
        )
        ttk.Label(box, text="Cols").grid(row=3, column=0, sticky="w")
        ttk.Spinbox(box, from_=2, to=30, width=5, textvariable=self.cols_var).grid(
            row=3, column=1, sticky="w"
        )
        ttk.Button(box, text="New grid", command=self.new_grid).grid(
            row=2, column=2, rowspan=2, padx=(4, 0), sticky="ew"
        )
        ttk.Label(box, text="Islands").grid(row=4, column=0, sticky="w")
        ttk.Spinbox(box, from_=2, to=150, width=5, textvariable=self.islands_var).grid(
            row=4, column=1, sticky="w"
        )
        ttk.Button(box, text="Random", command=self.random_puzzle).grid(
            row=4, column=2, padx=(4, 0), sticky="ew"
        )
        ttk.Label(
            box,
            text="Click cell: select & +1 | Keys 1-8: set | 0/Del/Right-click: clear",
            foreground="#555",
            font=("Segoe UI", 8),
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(3, 0))

        alg = ttk.LabelFrame(side, text="2. Algorithm & Parameters", padding=6)
        alg.pack(fill="x", pady=5)
        self.alg_var = tk.StringVar(value="bt")
        alg_row = ttk.Frame(alg)
        alg_row.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 4))
        for label, key in (
            ("Backtracking", "bt"),
            ("GA", "ga"),
            ("Memetic (MA)", "ma"),
        ):
            ttk.Radiobutton(
                alg_row,
                text=label,
                value=key,
                variable=self.alg_var,
                command=self._update_param_state,
            ).pack(side="left", padx=(0, 8))

        self.params = {
            "pop": tk.StringVar(value="100"),
            "gens": tk.StringVar(value="500"),
            "mut": tk.StringVar(value=""),
            "cx": tk.StringVar(value="0.8"),
            "elites": tk.StringVar(value="2"),
            "limit": tk.StringVar(value="30"),
            "ls_rate": tk.StringVar(value="0.3"),
            "ls_steps": tk.StringVar(value="10"),
            "selection": tk.StringVar(value="tournament"),
            "crossover": tk.StringVar(value="uniform"),
            "mutation": tk.StringVar(value="random_reset"),
            "survivors": tk.StringVar(value="generational"),
            "ls_strategy": tk.StringVar(value="steepest"),
            "learning": tk.StringVar(value="lamarckian"),
        }
        self.param_widgets: dict[str, ttk.Widget] = {}

        numeric_grid = (
            ("Pop size", "pop", "Gens", "gens"),
            ("Cx rate", "cx", "Mut (auto)", "mut"),
            ("Elites", "elites", "Limit (s)", "limit"),
            ("LS rate", "ls_rate", "LS steps", "ls_steps"),
        )
        for r, (l1, k1, l2, k2) in enumerate(numeric_grid, start=1):
            ttk.Label(alg, text=l1).grid(row=r, column=0, sticky="w", pady=1)
            e1 = ttk.Entry(alg, width=7, textvariable=self.params[k1])
            e1.grid(row=r, column=1, sticky="w", padx=(2, 8), pady=1)
            self.param_widgets[k1] = e1
            ttk.Label(alg, text=l2).grid(row=r, column=2, sticky="w", pady=1)
            e2 = ttk.Entry(alg, width=7, textvariable=self.params[k2])
            e2.grid(row=r, column=3, sticky="e", padx=(2, 0), pady=1)
            self.param_widgets[k2] = e2

        combo_spec = (
            ("Selection", "selection", SELECTION_METHODS),
            ("Crossover", "crossover", CROSSOVER_KINDS),
            ("Mutation", "mutation", MUTATION_KINDS),
            ("Survivors", "survivors", SURVIVOR_METHODS),
            ("LS Strategy", "ls_strategy", LS_STRATEGIES),
            ("Learning", "learning", LEARNING_MODES),
        )
        for idx, (label, key, vals) in enumerate(combo_spec):
            row = 5 + idx // 2
            col = (idx % 2) * 2
            ttk.Label(alg, text=label).grid(row=row, column=col, sticky="w", pady=1)
            cb = ttk.Combobox(
                alg,
                state="readonly",
                width=12,
                values=vals,
                textvariable=self.params[key],
            )
            cb.grid(
                row=row,
                column=col + 1,
                sticky="ew",
                padx=(2, 6 if col == 0 else 0),
                pady=1,
            )
            if key == "survivors":
                cb.bind("<<ComboboxSelected>>", lambda _e: self._update_param_state())
            self.param_widgets[key] = cb

        vis_row = ttk.Frame(alg)
        vis_row.grid(row=8, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        self.live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(vis_row, text="Live view", variable=self.live_var).pack(
            side="left"
        )
        ttk.Label(vis_row, text="Speed:").pack(side="left", padx=(10, 4))
        self.speed_var = tk.StringVar(value="Fast")
        ttk.Combobox(
            vis_row,
            state="readonly",
            width=9,
            values=tuple(SPEED_DELAYS.keys()),
            textvariable=self.speed_var,
        ).pack(side="left")

        run = ttk.LabelFrame(side, text="3. Run & Statistics", padding=6)
        run.pack(fill="x", pady=5)
        self.solve_btn = ttk.Button(run, text="Solve", command=self.solve)
        self.solve_btn.grid(row=0, column=0, sticky="ew")
        self.stop_btn = ttk.Button(run, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(run, text="Clear", command=self.clear_solution).grid(
            row=0, column=2, sticky="ew"
        )
        run.columnconfigure((0, 1, 2), weight=1)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(run, textvariable=self.status_var, wraplength=330, justify="left").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(5, 0)
        )
        self.stats_var = tk.StringVar(value="")
        ttk.Label(
            run, textvariable=self.stats_var, justify="left", foreground="#1f4e79"
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(2, 0))

        self.hist_canvas = tk.Canvas(
            side,
            width=330,
            height=110,
            bg="white",
            highlightthickness=1,
            highlightbackground="#bbb",
        )
        self.hist_canvas.pack(fill="x", pady=(5, 0))
        ttk.Label(
            side,
            text="Fitness curve (orange = best, teal = population mean)",
            foreground="#555",
            font=("Segoe UI", 8),
        ).pack(anchor="w")

        self._update_param_state()

    def _add_legend_swatch(
        self, parent: ttk.Frame, color: str, text: str, is_line: bool = False
    ) -> None:
        cv = tk.Canvas(parent, width=16, height=14, highlightthickness=0)
        cv.pack(side="left", padx=(0, 3))
        if is_line:
            cv.create_line(2, 7, 14, 7, fill=color, width=3)
        else:
            cv.create_oval(2, 1, 14, 13, fill=color, outline=ISLAND_EDGE, width=1.5)
        ttk.Label(parent, text=text, font=("Segoe UI", 8)).pack(side="left", padx=(0, 8))

    def _update_param_state(self) -> None:
        alg = self.alg_var.get()
        ga_keys = {
            "pop",
            "gens",
            "mut",
            "cx",
            "elites",
            "limit",
            "selection",
            "crossover",
            "mutation",
            "survivors",
        }
        ma_keys = ga_keys | {"ls_rate", "ls_steps", "ls_strategy", "learning"}
        active = {"bt": {"limit"}, "ga": ga_keys, "ma": ma_keys}[alg]
        if self.params["survivors"].get() == "mu_plus_lambda":
            active = active - {"elites"}

        combos = {
            "selection",
            "crossover",
            "mutation",
            "survivors",
            "ls_strategy",
            "learning",
        }
        for key, widget in self.param_widgets.items():
            if key in active:
                widget.configure(state="readonly" if key in combos else "normal")
            else:
                widget.configure(state="disabled")

        defaults = {"ga": ("100", "500"), "ma": ("50", "200")}
        if alg in defaults and not self._busy():
            self.params["pop"].set(defaults[alg][0])
            self.params["gens"].set(defaults[alg][1])

    def _load_builtin_list(self) -> None:
        names = []
        if os.path.isdir(PUZZLE_DIR):
            names = sorted(n for n in os.listdir(PUZZLE_DIR) if n.endswith(".txt"))
        self.puzzle_box["values"] = names

    def _set_puzzle(self, puzzle: Puzzle) -> None:
        self.rows, self.cols = puzzle.rows, puzzle.cols
        self.cells = {(i.row, i.col): i.required for i in puzzle.islands}
        self.selected_cell = None
        self.rows_var.set(str(self.rows))
        self.cols_var.set(str(self.cols))
        self.islands_var.set(str(puzzle.n_islands))
        self._rebuild(reset_solution=True)

    def _update_violations_label(self) -> None:
        if self.puzzle and self.solution is not None:
            v = self.puzzle.count_violations(self.solution)
            self.violations_var.set(
                f"Capacity: {v['capacity']} | Crossings: {v['crossings']} | Components: {v['components']}"
            )
        else:
            self.violations_var.set("Capacity: - | Crossings: - | Components: -")

    def _rebuild(self, reset_solution: bool = True) -> None:
        try:
            self.puzzle = Puzzle(self.rows, self.cols, self.cells) if self.cells else None
        except ValueError as exc:
            self.puzzle = None
            messagebox.showerror("Invalid puzzle", str(exc))
        if reset_solution:
            self.solution = None
            self.history = []
            self.avg_history = []
            self.stats_var.set("")
        if self.puzzle:
            self.status_var.set(
                f"{self.puzzle.n_islands} islands, {self.puzzle.n_edges} candidate bridges."
            )
        else:
            self.status_var.set("Empty grid: click cells to add islands.")
        self._update_violations_label()
        self.redraw()
        self._draw_history()

    def load_builtin(self) -> None:
        name = self.puzzle_box.get()
        if not name:
            return
        try:
            self._set_puzzle(Puzzle.from_file(os.path.join(PUZZLE_DIR, name)))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot load puzzle", str(exc))

    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open puzzle",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._set_puzzle(Puzzle.from_file(path))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot load puzzle", str(exc))

    def save_file(self) -> None:
        if not self.puzzle:
            messagebox.showinfo("Nothing to save", "The grid has no islands yet.")
            return
        path = filedialog.asksaveasfilename(
            title="Save puzzle",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.puzzle.to_text())

    def _read_int(self, var: tk.StringVar, name: str, lo: int, hi: int) -> int | None:
        try:
            value = int(var.get())
        except ValueError:
            messagebox.showerror("Invalid value", f"{name} must be a whole number.")
            return None
        if not lo <= value <= hi:
            messagebox.showerror("Invalid value", f"{name} must be between {lo} and {hi}.")
            return None
        return value

    def new_grid(self) -> None:
        rows = self._read_int(self.rows_var, "Rows", 2, 30)
        cols = self._read_int(self.cols_var, "Columns", 2, 30)
        if rows is None or cols is None:
            return
        self.rows, self.cols, self.cells = rows, cols, {}
        self.selected_cell = None
        self._rebuild()

    def random_puzzle(self) -> None:
        rows = self._read_int(self.rows_var, "Rows", 2, 30)
        cols = self._read_int(self.cols_var, "Columns", 2, 30)
        n = self._read_int(self.islands_var, "Islands", 2, 150)
        if None in (rows, cols, n):
            return
        if n > rows * cols // 2:
            messagebox.showerror("Too many islands", "Choose fewer islands or a bigger grid.")
            return
        try:
            puzzle, _ = generate_puzzle(rows, cols, n)
        except RuntimeError as exc:
            messagebox.showerror("Could not generate", str(exc))
            return
        self._set_puzzle(puzzle)

    def _edit_click(self, event, mode: int) -> None:
        if self._busy():
            return
        self.canvas.focus_set()
        pos = cell_at(event.x - self.ox, event.y - self.oy, self.cell, self.rows, self.cols)
        if pos is None:
            return
        self.selected_cell = pos
        if mode == 0:
            self.cells.pop(pos, None)
        else:
            nxt = self.cells.get(pos, 0) + 1
            if nxt > 8:
                self.cells.pop(pos, None)
            else:
                self.cells[pos] = nxt
        self._rebuild()

    def _on_canvas_key(self, event) -> None:
        if self._busy() or self.selected_cell is None:
            return
        r, c = self.selected_cell
        if event.keysym in ("Up", "Down", "Left", "Right"):
            dr, dc = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}[event.keysym]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                self.selected_cell = (nr, nc)
                self.redraw()
            return
        if event.keysym in ("BackSpace", "Delete") or event.char == "0":
            self.cells.pop(self.selected_cell, None)
            self._rebuild()
        elif event.char in "12345678":
            self.cells[self.selected_cell] = int(event.char)
            self._rebuild()

    def redraw(self) -> None:
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        self.cell = min(w / self.cols, h / self.rows)
        self.ox = (w - self.cell * self.cols) / 2
        self.oy = (h - self.cell * self.rows) / 2
        radius = self.cell * 0.34

        for r in range(self.rows):
            for col in range(self.cols):
                x = self.ox + (col + 0.5) * self.cell
                y = self.oy + (r + 0.5) * self.cell
                c.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill=DOT, outline="")

        if self.selected_cell is not None:
            sr, sc = self.selected_cell
            x0 = self.ox + sc * self.cell + 2
            y0 = self.oy + sr * self.cell + 2
            x1 = x0 + self.cell - 4
            y1 = y0 + self.cell - 4
            c.create_rectangle(
                x0, y0, x1, y1, outline=SELECT_OUTLINE, width=2, dash=(4, 2)
            )

        if self.puzzle:
            for x1, y1, x2, y2, bad in bridge_lines(
                self.puzzle, self.solution, self.cell, radius
            ):
                c.create_line(
                    self.ox + x1,
                    self.oy + y1,
                    self.ox + x2,
                    self.oy + y2,
                    width=max(2, self.cell * 0.05),
                    fill=BRIDGE_BAD if bad else BRIDGE,
                )
            for isl in self.puzzle.islands:
                self._draw_island(
                    isl.row,
                    isl.col,
                    isl.required,
                    island_state(self.puzzle, self.solution, isl.id),
                    radius,
                )
        else:
            for (r, col), n in self.cells.items():
                self._draw_island(r, col, n, "idle", radius)

    def _draw_island(
        self, r: int, col: int, number: int, state: str, radius: float
    ) -> None:
        x = self.ox + (col + 0.5) * self.cell
        y = self.oy + (r + 0.5) * self.cell
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            fill=ISLAND_FILL[state],
            outline=ISLAND_EDGE,
            width=2,
        )
        self.canvas.create_text(
            x,
            y,
            text=str(number),
            fill="#111",
            font=("Segoe UI", max(9, int(radius * 0.95)), "bold"),
        )

    def _draw_history(self) -> None:
        c = self.hist_canvas
        c.delete("all")
        c.update_idletasks()
        w, h = max(c.winfo_width(), 100), max(c.winfo_height(), 60)
        if len(self.history) < 2:
            c.create_text(w / 2, h / 2, text="(no curve yet)", fill="#999")
            return
        top = max(max(self.history), max(self.avg_history) if self.avg_history else 0) or 1
        n = len(self.history)
        if len(self.avg_history) == n:
            avg_pts = []
            for i, v in enumerate(self.avg_history):
                avg_pts += [8 + (w - 16) * i / (n - 1), h - 8 - (h - 16) * v / top]
            c.create_line(*avg_pts, fill="#4c9f9f", width=1.5)
        pts = []
        for i, v in enumerate(self.history):
            pts += [8 + (w - 16) * i / (n - 1), h - 8 - (h - 16) * v / top]
        c.create_line(*pts, fill="#dd8452", width=2)
        c.create_text(10, 8, anchor="w", text=f"{top:.1f}", fill="#555", font=("Segoe UI", 8))
        c.create_text(10, h - 8, anchor="w", text="0", fill="#555", font=("Segoe UI", 8))

    def _busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _collect_options(self):
        alg = self.alg_var.get()
        try:
            limit = float(self.params["limit"].get())
            if limit <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid value", "Time limit must be a positive number.")
            return None
        opts = {
            "alg": alg,
            "limit": limit,
            "delay": SPEED_DELAYS.get(self.speed_var.get(), 0.0),
        }
        if alg == "bt":
            return opts
        pop = self._read_int(self.params["pop"], "Population size", 4, 2000)
        gens = self._read_int(self.params["gens"], "Generations", 1, 100000)
        elites = self._read_int(self.params["elites"], "Elites", 0, 500)
        if None in (pop, gens, elites):
            return None
        try:
            cx = float(self.params["cx"].get())
            mut_text = self.params["mut"].get().strip()
            mut = float(mut_text) if mut_text else None
            if not 0 <= cx <= 1 or (mut is not None and not 0 <= mut <= 1):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid value", "Crossover / mutation rates must be between 0 and 1."
            )
            return None
        opts.update(
            pop=pop,
            gens=gens,
            cx=cx,
            mut=mut,
            elites=elites,
            selection=self.params["selection"].get(),
            crossover=self.params["crossover"].get(),
            mutation=self.params["mutation"].get(),
            survivors=self.params["survivors"].get(),
        )
        if alg == "ma":
            try:
                ls_rate = float(self.params["ls_rate"].get())
                if not 0 <= ls_rate <= 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid value", "Local-search rate must be between 0 and 1.")
                return None
            steps = self._read_int(self.params["ls_steps"], "Local-search steps", 1, 1000)
            if steps is None:
                return None
            opts.update(
                ls_rate=ls_rate,
                ls_steps=steps,
                ls_strategy=self.params["ls_strategy"].get(),
                learning=self.params["learning"].get(),
            )
        return opts

    def solve(self) -> None:
        if self._busy():
            return
        if not self.puzzle or self.puzzle.n_islands < 2:
            messagebox.showinfo("Nothing to solve", "Add at least two islands first.")
            return
        if sum(self.puzzle.required) % 2:
            messagebox.showwarning(
                "No solution possible",
                "The island numbers sum to an odd total, so no valid bridge configuration exists.",
            )
            return
        opts = self._collect_options()
        if opts is None:
            return

        self.solution, self.history, self.avg_history = None, [], []
        self.stop_flag.clear()
        self.solve_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("Solving...")
        self.stats_var.set("")
        self._update_violations_label()
        self.redraw()
        self._draw_history()

        puzzle, live = self.puzzle, self.live_var.get()
        self.worker = threading.Thread(
            target=self._worker, args=(puzzle, opts, live), daemon=True
        )
        self.worker.start()

    def _worker(self, puzzle: Puzzle, opts: dict, live: bool) -> None:
        delay = opts["delay"] if live else 0.0

        def callback(sol, info):
            if self.stop_flag.is_set():
                raise _StopRequested
            if live:
                self.queue.put(("progress", sol, info))
                if delay > 0 and self.stop_flag.wait(delay):
                    raise _StopRequested

        try:
            alg = opts["alg"]
            if alg == "bt":
                sol, stats = solve_backtracking(
                    puzzle, timeout=opts["limit"], callback=callback
                )
            elif alg == "ga":
                sol, stats = run_ga(
                    puzzle,
                    pop_size=opts["pop"],
                    generations=opts["gens"],
                    crossover_rate=opts["cx"],
                    mutation_rate=opts["mut"],
                    selection_method=opts["selection"],
                    crossover_kind=opts["crossover"],
                    mutation_kind=opts["mutation"],
                    survivor_method=opts["survivors"],
                    elite_count=opts["elites"],
                    callback=callback,
                    time_limit=opts["limit"],
                )
            else:
                sol, stats = run_ma(
                    puzzle,
                    pop_size=opts["pop"],
                    generations=opts["gens"],
                    crossover_rate=opts["cx"],
                    mutation_rate=opts["mut"],
                    local_search_rate=opts["ls_rate"],
                    local_search_steps=opts["ls_steps"],
                    selection_method=opts["selection"],
                    crossover_kind=opts["crossover"],
                    mutation_kind=opts["mutation"],
                    survivor_method=opts["survivors"],
                    ls_strategy=opts["ls_strategy"],
                    learning_mode=opts["learning"],
                    elite_count=opts["elites"],
                    callback=callback,
                    time_limit=opts["limit"],
                )
            self.queue.put(("done", sol, {**stats, "alg": alg}))
        except _StopRequested:
            self.queue.put(("stopped", None, {}))
        except Exception as exc:
            self.queue.put(("error", None, {"message": str(exc)}))

    def stop(self) -> None:
        if self._busy():
            self.stop_flag.set()
            self.status_var.set("Stopping...")

    def clear_solution(self) -> None:
        if self._busy():
            return
        self.solution, self.history, self.avg_history = None, [], []
        self.stats_var.set("")
        self.status_var.set("Solution cleared.")
        self._update_violations_label()
        self.redraw()
        self._draw_history()

    def _poll_queue(self) -> None:
        latest_progress = None
        try:
            while True:
                kind, sol, info = self.queue.get_nowait()
                if kind == "progress":
                    latest_progress = (sol, info)
                    if "fitness" in info:
                        self.history.append(info["fitness"])
                        if "mean_fitness" in info:
                            self.avg_history.append(info["mean_fitness"])
                else:
                    self._finish(kind, sol, info)
                    latest_progress = None
        except queue.Empty:
            pass
        if latest_progress:
            sol, info = latest_progress
            self.solution = sol
            if "generation" in info:
                self.stats_var.set(
                    f"generation {info['generation']}   best fitness {info['fitness']}"
                )
            else:
                self.stats_var.set(
                    f"nodes: {info.get('nodes', 0):,}   backtracks: {info.get('backtracks', 0):,}"
                )
            self._update_violations_label()
            self.redraw()
            self._draw_history()
        self.root.after(80, self._poll_queue)

    def _finish(self, kind: str, sol, info: dict) -> None:
        self.solve_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        if kind == "stopped":
            self.status_var.set("Stopped by user.")
            return
        if kind == "error":
            self.status_var.set("Error.")
            messagebox.showerror("Solver error", info.get("message", "Unknown error"))
            return

        self.solution = sol
        if info.get("history"):
            self.history = list(info["history"])
        if info.get("avg_history"):
            self.avg_history = list(info["avg_history"])
        solved = bool(sol) and self.puzzle.is_solved(sol)
        if info["alg"] == "bt":
            effort = f"nodes: {info['nodes']:,}   backtracks: {info['backtracks']:,}"
            if info.get("timed_out"):
                self.status_var.set("Time limit reached - no solution found.")
            elif not solved:
                self.status_var.set("No solution exists for this puzzle.")
            else:
                self.status_var.set("Solved.")
        else:
            effort = (
                f"generations: {info['generations']}   evaluations: {info['evaluations']:,}   "
                f"best fitness: {info['best_fitness']}"
            )
            self.status_var.set(
                "Solved."
                if solved
                else "Not solved - showing best candidate found."
            )
        self.stats_var.set(f"time: {info['time']:.3f} s\n{effort}")
        self._update_violations_label()
        self.redraw()
        self._draw_history()


def run_app() -> None:
    """Launch the Tkinter solver window."""
    root = tk.Tk()
    App(root)
    root.mainloop()
