"""
ui.py
=====
Tkinter interface for the Hashiwokakero solver.

* choose a puzzle (built-in files, any .txt file, a random one, or build your own
  by clicking on the grid),
* choose the algorithm (Backtracking / GA / MA) and its parameters,
* watch the solution being built, see the statistics and the fitness curve.

The solvers run in a background thread so the window never freezes; they send
progress through a queue that the Tk main loop polls.

The drawing geometry (``bridge_lines``, ``island_state``) is written as plain
functions without any Tkinter code so it can be tested on its own.
"""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .backtracking import solve_backtracking
from .genetic import run_ga
from .memetic import run_ma
from .puzzle import Puzzle, generate_puzzle

PUZZLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "puzzles")

# Colours
BG = "#fafafa"
DOT = "#d0d0d0"
ISLAND_FILL = {"ok": "#c8f0c8", "short": "#ffe0b2", "over": "#ffb3b3", "idle": "#ffffff"}
ISLAND_EDGE = "#333333"
BRIDGE = "#1f4e79"
BRIDGE_BAD = "#d62728"


# ---------------------------------------------------------------------- #
# Pure helpers (no Tkinter)
# ---------------------------------------------------------------------- #
def island_state(puzzle: Puzzle, solution, island_id: int) -> str:
    """'idle' (no solution shown), 'ok', 'short' (too few bridges) or 'over'."""
    if solution is None:
        return "idle"
    deg = puzzle.degrees(solution)[island_id]
    need = puzzle.required[island_id]
    return "ok" if deg == need else ("short" if deg < need else "over")


def bridge_lines(puzzle: Puzzle, solution, cell: float, radius: float):
    """
    Line segments for every built bridge.

    Returns a list of ``(x1, y1, x2, y2, is_crossing)``. A double bridge yields
    two parallel segments. Coordinates are centred inside each grid cell and
    shortened so the lines start at the border of the island circles.
    """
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
        gap = cell * 0.08                       # distance between the two lines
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
    """Grid cell under a canvas coordinate, or None when outside the grid."""
    if cell <= 0 or x < 0 or y < 0:
        return None
    c, r = int(x // cell), int(y // cell)
    return (r, c) if 0 <= r < rows and 0 <= c < cols else None


class _StopRequested(Exception):
    """Raised inside the solver callback when the user presses Stop."""


# ---------------------------------------------------------------------- #
# Application
# ---------------------------------------------------------------------- #
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Hashiwokakero (Bridges) Solver - Backtracking / GA / MA")
        root.geometry("1180x740")
        root.minsize(980, 620)

        self.rows, self.cols = 8, 8
        self.cells: dict[tuple[int, int], int] = {}
        self.puzzle: Puzzle | None = None
        self.solution: list[int] | None = None
        self.history: list[int] = []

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

    # ------------------------------------------------------------ layout --
    def _build_widgets(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(main, bg=BG, highlightthickness=1, highlightbackground="#bbb")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", lambda e: self._edit_click(e, +1))
        self.canvas.bind("<Button-3>", lambda e: self._edit_click(e, 0))
        self.canvas.bind("<Button-2>", lambda e: self._edit_click(e, 0))

        side = ttk.Frame(main, padding=(10, 0, 0, 0))
        side.grid(row=0, column=1, sticky="ns")

        # -- puzzle ------------------------------------------------------
        box = ttk.LabelFrame(side, text="1. Puzzle", padding=6)
        box.pack(fill="x", pady=(0, 6))
        self.puzzle_box = ttk.Combobox(box, state="readonly", width=24)
        self.puzzle_box.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(box, text="Load", command=self.load_builtin).grid(row=0, column=2, padx=(4, 0))
        ttk.Button(box, text="Open file...", command=self.open_file).grid(row=1, column=0, sticky="ew", pady=3)
        ttk.Button(box, text="Save puzzle...", command=self.save_file).grid(row=1, column=1, columnspan=2, sticky="ew", pady=3)

        self.rows_var = tk.StringVar(value="8")
        self.cols_var = tk.StringVar(value="8")
        self.islands_var = tk.StringVar(value="14")
        ttk.Label(box, text="Rows").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(box, from_=2, to=30, width=5, textvariable=self.rows_var).grid(row=2, column=1, sticky="w")
        ttk.Label(box, text="Columns").grid(row=3, column=0, sticky="w")
        ttk.Spinbox(box, from_=2, to=30, width=5, textvariable=self.cols_var).grid(row=3, column=1, sticky="w")
        ttk.Button(box, text="New empty grid", command=self.new_grid).grid(row=2, column=2, rowspan=2, padx=(4, 0))
        ttk.Label(box, text="Islands").grid(row=4, column=0, sticky="w")
        ttk.Spinbox(box, from_=2, to=150, width=5, textvariable=self.islands_var).grid(row=4, column=1, sticky="w")
        ttk.Button(box, text="Random puzzle", command=self.random_puzzle).grid(row=4, column=2, padx=(4, 0))
        ttk.Label(box, text="Left click: +1 on a cell (1-8, then empty)\nRight click: clear the cell",
                  foreground="#555").grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # -- algorithm ---------------------------------------------------
        alg = ttk.LabelFrame(side, text="2. Algorithm", padding=6)
        alg.pack(fill="x", pady=6)
        self.alg_var = tk.StringVar(value="bt")
        for i, (label, key) in enumerate((("Backtracking", "bt"), ("Genetic Algorithm (GA)", "ga"),
                                          ("Memetic Algorithm (MA)", "ma"))):
            ttk.Radiobutton(alg, text=label, value=key, variable=self.alg_var,
                            command=self._update_param_state).grid(row=i, column=0, columnspan=4, sticky="w")

        self.params = {
            "pop": tk.StringVar(value="100"), "gens": tk.StringVar(value="500"),
            "mut": tk.StringVar(value=""), "cx": tk.StringVar(value="0.8"),
            "ls_rate": tk.StringVar(value="0.3"), "ls_steps": tk.StringVar(value="10"),
            "limit": tk.StringVar(value="30"),
        }
        self.param_widgets = {}
        spec = (("Population size", "pop"), ("Generations", "gens"),
                ("Mutation rate (blank = auto)", "mut"), ("Crossover rate", "cx"),
                ("Local-search rate (MA)", "ls_rate"), ("Local-search steps (MA)", "ls_steps"),
                ("Time limit (s)", "limit"))
        for r, (label, key) in enumerate(spec, start=3):
            ttk.Label(alg, text=label).grid(row=r, column=0, columnspan=2, sticky="w")
            ent = ttk.Entry(alg, width=8, textvariable=self.params[key])
            ent.grid(row=r, column=2, columnspan=2, sticky="e", pady=1)
            self.param_widgets[key] = ent
        self.live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(alg, text="Show progress while solving", variable=self.live_var).grid(
            row=10, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # -- run ---------------------------------------------------------
        run = ttk.LabelFrame(side, text="3. Run", padding=6)
        run.pack(fill="x", pady=6)
        self.solve_btn = ttk.Button(run, text="Solve", command=self.solve)
        self.solve_btn.grid(row=0, column=0, sticky="ew")
        self.stop_btn = ttk.Button(run, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(run, text="Clear solution", command=self.clear_solution).grid(row=0, column=2, sticky="ew")
        run.columnconfigure((0, 1, 2), weight=1)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(run, textvariable=self.status_var, wraplength=300, justify="left").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.stats_var = tk.StringVar(value="")
        ttk.Label(run, textvariable=self.stats_var, justify="left", foreground="#1f4e79").grid(
            row=2, column=0, columnspan=3, sticky="w")

        # -- fitness curve -----------------------------------------------
        self.hist_canvas = tk.Canvas(side, width=300, height=110, bg="white",
                                     highlightthickness=1, highlightbackground="#bbb")
        self.hist_canvas.pack(fill="x", pady=(6, 0))
        ttk.Label(side, text="Best fitness per generation (GA / MA)", foreground="#555").pack(anchor="w")

        self._update_param_state()

    def _update_param_state(self) -> None:
        alg = self.alg_var.get()
        active = {
            "bt": {"limit"},
            "ga": {"pop", "gens", "mut", "cx", "limit"},
            "ma": {"pop", "gens", "mut", "cx", "ls_rate", "ls_steps", "limit"},
        }[alg]
        for key, widget in self.param_widgets.items():
            widget.configure(state="normal" if key in active else "disabled")
        defaults = {"ga": ("100", "500"), "ma": ("50", "200")}
        if alg in defaults:
            self.params["pop"].set(defaults[alg][0])
            self.params["gens"].set(defaults[alg][1])

    # ----------------------------------------------------- puzzle control --
    def _load_builtin_list(self) -> None:
        names = []
        if os.path.isdir(PUZZLE_DIR):
            names = sorted(n for n in os.listdir(PUZZLE_DIR) if n.endswith(".txt"))
        self.puzzle_box["values"] = names

    def _set_puzzle(self, puzzle: Puzzle) -> None:
        self.rows, self.cols = puzzle.rows, puzzle.cols
        self.cells = {(i.row, i.col): i.required for i in puzzle.islands}
        self.rows_var.set(str(self.rows))
        self.cols_var.set(str(self.cols))
        self.islands_var.set(str(puzzle.n_islands))
        self._rebuild(reset_solution=True)

    def _rebuild(self, reset_solution: bool = True) -> None:
        try:
            self.puzzle = Puzzle(self.rows, self.cols, self.cells) if self.cells else None
        except ValueError as exc:
            self.puzzle = None
            messagebox.showerror("Invalid puzzle", str(exc))
        if reset_solution:
            self.solution = None
            self.history = []
            self.stats_var.set("")
        if self.puzzle:
            self.status_var.set(f"{self.puzzle.n_islands} islands, {self.puzzle.n_edges} candidate bridges.")
        else:
            self.status_var.set("Empty grid: click cells to add islands.")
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
        path = filedialog.askopenfilename(title="Open puzzle", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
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
        path = filedialog.asksaveasfilename(title="Save puzzle", defaultextension=".txt",
                                            filetypes=[("Text files", "*.txt")])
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
        pos = cell_at(event.x - self.ox, event.y - self.oy, self.cell, self.rows, self.cols)
        if pos is None:
            return
        if mode == 0:
            self.cells.pop(pos, None)
        else:
            nxt = self.cells.get(pos, 0) + 1
            if nxt > 8:
                self.cells.pop(pos, None)
            else:
                self.cells[pos] = nxt
        self._rebuild()

    # ------------------------------------------------------------ drawing --
    def redraw(self) -> None:
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        self.cell = min(w / self.cols, h / self.rows)
        self.ox = (w - self.cell * self.cols) / 2
        self.oy = (h - self.cell * self.rows) / 2
        radius = self.cell * 0.34

        for r in range(self.rows):                       # faint grid dots
            for col in range(self.cols):
                x = self.ox + (col + 0.5) * self.cell
                y = self.oy + (r + 0.5) * self.cell
                c.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill=DOT, outline="")

        if self.puzzle:
            for x1, y1, x2, y2, bad in bridge_lines(self.puzzle, self.solution, self.cell, radius):
                c.create_line(self.ox + x1, self.oy + y1, self.ox + x2, self.oy + y2,
                              width=max(2, self.cell * 0.05), fill=BRIDGE_BAD if bad else BRIDGE)
            for isl in self.puzzle.islands:
                self._draw_island(isl.row, isl.col, isl.required,
                                  island_state(self.puzzle, self.solution, isl.id), radius)
        else:
            for (r, col), n in self.cells.items():
                self._draw_island(r, col, n, "idle", radius)

    def _draw_island(self, r: int, col: int, number: int, state: str, radius: float) -> None:
        x = self.ox + (col + 0.5) * self.cell
        y = self.oy + (r + 0.5) * self.cell
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                fill=ISLAND_FILL[state], outline=ISLAND_EDGE, width=2)
        self.canvas.create_text(x, y, text=str(number), fill="#111",
                                font=("Segoe UI", max(9, int(radius * 0.95)), "bold"))

    def _draw_history(self) -> None:
        c = self.hist_canvas
        c.delete("all")
        c.update_idletasks()
        w, h = max(c.winfo_width(), 100), max(c.winfo_height(), 60)
        if len(self.history) < 2:
            c.create_text(w / 2, h / 2, text="(no curve yet)", fill="#999")
            return
        top = max(self.history) or 1
        n = len(self.history)
        pts = []
        for i, v in enumerate(self.history):
            pts += [8 + (w - 16) * i / (n - 1), h - 8 - (h - 16) * v / top]
        c.create_line(*pts, fill="#dd8452", width=2)
        c.create_text(10, 8, anchor="w", text=f"{top}", fill="#555", font=("Segoe UI", 8))
        c.create_text(10, h - 8, anchor="w", text="0", fill="#555", font=("Segoe UI", 8))

    # ------------------------------------------------------------ solving --
    def _busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _collect_options(self):
        """Read and validate the parameter fields. Returns a dict or None."""
        alg = self.alg_var.get()
        try:
            limit = float(self.params["limit"].get())
            if limit <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid value", "Time limit must be a positive number.")
            return None
        opts = {"alg": alg, "limit": limit}
        if alg == "bt":
            return opts
        pop = self._read_int(self.params["pop"], "Population size", 4, 2000)
        gens = self._read_int(self.params["gens"], "Generations", 1, 100000)
        if pop is None or gens is None:
            return None
        try:
            cx = float(self.params["cx"].get())
            mut_text = self.params["mut"].get().strip()
            mut = float(mut_text) if mut_text else None
            if not 0 <= cx <= 1 or (mut is not None and not 0 <= mut <= 1):
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid value", "Crossover / mutation rates must be numbers between 0 and 1.")
            return None
        opts.update(pop=pop, gens=gens, cx=cx, mut=mut)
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
            opts.update(ls_rate=ls_rate, ls_steps=steps)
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
                "The island numbers add up to an odd number, but every bridge "
                "counts for two islands, so this puzzle cannot be solved.")
            return
        opts = self._collect_options()
        if opts is None:
            return

        self.solution, self.history = None, []
        self.stop_flag.clear()
        self.solve_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("Solving...")
        self.stats_var.set("")
        self.redraw()
        self._draw_history()

        puzzle, live = self.puzzle, self.live_var.get()
        self.worker = threading.Thread(target=self._worker, args=(puzzle, opts, live), daemon=True)
        self.worker.start()

    def _worker(self, puzzle: Puzzle, opts: dict, live: bool) -> None:
        def callback(sol, info):
            if self.stop_flag.is_set():
                raise _StopRequested
            if live:
                self.queue.put(("progress", sol, info))

        try:
            alg = opts["alg"]
            if alg == "bt":
                sol, stats = solve_backtracking(puzzle, timeout=opts["limit"], callback=callback)
            elif alg == "ga":
                sol, stats = run_ga(puzzle, pop_size=opts["pop"], generations=opts["gens"],
                                    crossover_rate=opts["cx"], mutation_rate=opts["mut"],
                                    callback=callback, time_limit=opts["limit"])
            else:
                sol, stats = run_ma(puzzle, pop_size=opts["pop"], generations=opts["gens"],
                                    crossover_rate=opts["cx"], mutation_rate=opts["mut"],
                                    local_search_rate=opts["ls_rate"],
                                    local_search_steps=opts["ls_steps"],
                                    callback=callback, time_limit=opts["limit"])
            self.queue.put(("done", sol, {**stats, "alg": alg}))
        except _StopRequested:
            self.queue.put(("stopped", None, {}))
        except Exception as exc:                      # show unexpected errors in the UI
            self.queue.put(("error", None, {"message": str(exc)}))

    def stop(self) -> None:
        if self._busy():
            self.stop_flag.set()
            self.status_var.set("Stopping...")

    def clear_solution(self) -> None:
        if self._busy():
            return
        self.solution, self.history = None, []
        self.stats_var.set("")
        self.status_var.set("Solution cleared.")
        self.redraw()
        self._draw_history()

    def _poll_queue(self) -> None:
        latest_progress = None
        try:
            while True:
                kind, sol, info = self.queue.get_nowait()
                if kind == "progress":
                    latest_progress = (sol, info)         # only draw the newest one
                    if "fitness" in info:
                        self.history.append(info["fitness"])
                else:
                    self._finish(kind, sol, info)
                    latest_progress = None
        except queue.Empty:
            pass
        if latest_progress:
            sol, info = latest_progress
            self.solution = sol
            if "generation" in info:
                self.stats_var.set(f"generation {info['generation']}   best fitness {info['fitness']}")
            else:
                self.stats_var.set(f"nodes explored: {info.get('nodes', 0):,}")
            self.redraw()
            self._draw_history()
        self.root.after(80, self._poll_queue)

    def _finish(self, kind: str, sol, info: dict) -> None:
        self.solve_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        if kind == "stopped":
            self.status_var.set("Stopped by the user.")
            return
        if kind == "error":
            self.status_var.set("Error.")
            messagebox.showerror("Solver error", info.get("message", "Unknown error"))
            return

        self.solution = sol
        if info.get("history"):
            self.history = list(info["history"])
        solved = bool(sol) and self.puzzle.is_solved(sol)
        if info["alg"] == "bt":
            effort = f"nodes explored: {info['nodes']:,}"
            if info.get("timed_out"):
                self.status_var.set("Time limit reached - no solution found.")
            elif not solved:
                self.status_var.set("No solution exists for this puzzle.")
            else:
                self.status_var.set("Solved.")
        else:
            effort = (f"generations: {info['generations']}   best fitness: {info['best_fitness']}")
            self.status_var.set("Solved." if solved else
                                "Not solved - showing the best solution found (red = violations).")
        self.stats_var.set(f"time: {info['time']:.3f} s\n{effort}")
        self.redraw()
        self._draw_history()


def run_app() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()
