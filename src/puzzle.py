"""
puzzle.py
=========
Representation of a Hashiwokakero (Bridges) puzzle and all constraint checks.

Terminology
-----------
island   : a numbered cell. The number is the exact count of bridges it needs.
edge     : a *candidate* bridge between two islands that are neighbours in a
           row or a column (no other island lies between them).
solution : a list of ints in {0, 1, 2}, one value per edge, giving how many
           bridges are built on that edge. ``len(solution) == len(puzzle.edges)``.

Rules checked here
------------------
1. Bridges are horizontal / vertical only         (guaranteed by the edges)
2. A bridge joins two neighbouring islands         (guaranteed by the edges)
3. Island number == number of bridges touching it  -> capacity errors
4. At most two bridges between a pair of islands   (values are 0..2)
5. Bridges must not cross                          -> crossings
6. All islands form one connected network          -> components
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Island:
    id: int
    row: int
    col: int
    required: int


class Puzzle:
    """A Hashiwokakero puzzle on a ``rows x cols`` grid."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self, rows: int, cols: int, cells: dict[tuple[int, int], int]):
        """
        Parameters
        ----------
        rows, cols : grid size
        cells      : mapping (row, col) -> required bridges, island cells only
        """
        if rows < 1 or cols < 1:
            raise ValueError("Grid must have at least one row and one column.")
        for (r, c), n in cells.items():
            if not (0 <= r < rows and 0 <= c < cols):
                raise ValueError(f"Island at ({r}, {c}) is outside the grid.")
            if not 1 <= n <= 8:
                raise ValueError(
                    f"Island at ({r}, {c}) has invalid number {n} (must be 1-8)."
                )

        self.rows = rows
        self.cols = cols
        # Row-major order so island ids are stable and predictable.
        self.islands: list[Island] = [
            Island(i, r, c, cells[(r, c)]) for i, (r, c) in enumerate(sorted(cells))
        ]
        self.n_islands = len(self.islands)
        self.required: list[int] = [isl.required for isl in self.islands]

        self.edges: list[tuple[int, int]] = []
        self._build_edges()
        self.n_edges = len(self.edges)

        # incident[i] = indices of the edges touching island i
        self.incident: list[list[int]] = [[] for _ in range(self.n_islands)]
        for e, (a, b) in enumerate(self.edges):
            self.incident[a].append(e)
            self.incident[b].append(e)

        self.crossings: list[tuple[int, int]] = []
        # cross_map[e] = edges that would cross edge e
        self.cross_map: list[list[int]] = [[] for _ in range(self.n_edges)]
        self._build_crossings()

    @classmethod
    def from_text(cls, text: str) -> "Puzzle":
        """
        Parse a puzzle from text. One grid row per line, cells separated by
        spaces. A digit 1-8 is an island; '.' or '0' is an empty cell.
        Blank lines and lines starting with '#' are ignored.
        """
        lines = [ln.strip() for ln in text.splitlines()]
        lines = [ln for ln in lines if ln and not ln.startswith("#")]
        if not lines:
            raise ValueError("Puzzle file is empty.")

        grid = [ln.split() for ln in lines]
        width = len(grid[0])
        cells: dict[tuple[int, int], int] = {}
        for r, row in enumerate(grid):
            if len(row) != width:
                raise ValueError(
                    f"Row {r + 1} has {len(row)} cells but row 1 has {width}."
                )
            for c, token in enumerate(row):
                if token in (".", "0"):
                    continue
                if not (token.isdigit() and 1 <= int(token) <= 8):
                    raise ValueError(
                        f"Invalid cell '{token}' at row {r + 1}, column {c + 1}."
                    )
                cells[(r, c)] = int(token)
        if not cells:
            raise ValueError("Puzzle has no islands.")
        return cls(len(grid), width, cells)

    @classmethod
    def from_file(cls, path: str) -> "Puzzle":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_text(f.read())

    def to_text(self) -> str:
        grid = [["."] * self.cols for _ in range(self.rows)]
        for isl in self.islands:
            grid[isl.row][isl.col] = str(isl.required)
        return "\n".join(" ".join(row) for row in grid) + "\n"

    # ------------------------------------------------------------------ #
    # Candidate edges and crossings (computed once)
    # ------------------------------------------------------------------ #
    def _build_edges(self) -> None:
        """For each island find the first island to its right and below it."""
        at = {(i.row, i.col): i.id for i in self.islands}
        for isl in self.islands:
            for c in range(isl.col + 1, self.cols):          # to the right
                if (isl.row, c) in at:
                    self.edges.append((isl.id, at[(isl.row, c)]))
                    break
            for r in range(isl.row + 1, self.rows):          # downwards
                if (r, isl.col) in at:
                    self.edges.append((isl.id, at[(r, isl.col)]))
                    break

    def is_horizontal(self, e: int) -> bool:
        a, b = self.edges[e]
        return self.islands[a].row == self.islands[b].row

    def _build_crossings(self) -> None:
        horiz = [e for e in range(self.n_edges) if self.is_horizontal(e)]
        vert = [e for e in range(self.n_edges) if not self.is_horizontal(e)]
        for h in horiz:
            ha, hb = self.edges[h]
            row = self.islands[ha].row
            c1, c2 = sorted((self.islands[ha].col, self.islands[hb].col))
            for v in vert:
                va, vb = self.edges[v]
                col = self.islands[va].col
                r1, r2 = sorted((self.islands[va].row, self.islands[vb].row))
                # Strict inequalities: touching at an island is not a crossing.
                if c1 < col < c2 and r1 < row < r2:
                    self.crossings.append((h, v))
                    self.cross_map[h].append(v)
                    self.cross_map[v].append(h)

    # ------------------------------------------------------------------ #
    # Constraint checks
    # ------------------------------------------------------------------ #
    def empty_solution(self) -> list[int]:
        return [0] * self.n_edges

    def degrees(self, sol: list[int]) -> list[int]:
        """Number of bridges currently touching each island."""
        deg = [0] * self.n_islands
        for e, v in enumerate(sol):
            if v:
                a, b = self.edges[e]
                deg[a] += v
                deg[b] += v
        return deg

    def count_capacity_errors(self, sol: list[int]) -> int:
        """Sum over islands of |bridges - required|. Zero means every island is exact."""
        deg = self.degrees(sol)
        return sum(abs(deg[i] - self.required[i]) for i in range(self.n_islands))

    def count_crossings(self, sol: list[int]) -> int:
        """Number of pairs of crossing edges that are both actually built."""
        return sum(1 for a, b in self.crossings if sol[a] and sol[b])

    def components(self, sol: list[int]) -> list[list[int]]:
        """Connected groups of islands (union-find over the built bridges)."""
        parent = list(range(self.n_islands))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for e, v in enumerate(sol):
            if v:
                a, b = self.edges[e]
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
        groups: dict[int, list[int]] = {}
        for i in range(self.n_islands):
            groups.setdefault(find(i), []).append(i)
        return list(groups.values())

    def count_components(self, sol: list[int]) -> int:
        """Number of separate networks. A solved puzzle has exactly one."""
        return len(self.components(sol))

    def count_violations(self, sol: list[int]) -> dict[str, int]:
        return {
            "capacity": self.count_capacity_errors(sol),
            "crossings": self.count_crossings(sol),
            "components": self.count_components(sol),
        }

    def is_solved(self, sol: list[int]) -> bool:
        if sol is None or len(sol) != self.n_edges:
            return False
        if any(v not in (0, 1, 2) for v in sol):
            return False
        return (
            self.count_capacity_errors(sol) == 0
            and self.count_crossings(sol) == 0
            and self.count_components(sol) == 1
        )

    def render(self, sol: list[int]) -> str:
        """
        ASCII picture of a solution (used by the command-line mode).

        Islands show their number; bridges are drawn with
        ``-`` (single) / ``=`` (double) horizontally and ``|`` (single) / ``:`` (double) vertically.
        """
        grid = [["."] * self.cols for _ in range(self.rows)]
        for e, v in enumerate(sol):
            if not v:
                continue
            a, b = (self.islands[i] for i in self.edges[e])
            if a.row == b.row:
                ch = "-" if v == 1 else "="
                for c in range(a.col + 1, b.col):
                    grid[a.row][c] = ch
            else:
                ch = "|" if v == 1 else ":"
                for r in range(a.row + 1, b.row):
                    grid[r][a.col] = ch
        for isl in self.islands:
            grid[isl.row][isl.col] = str(isl.required)
        return "\n".join(" ".join(row) for row in grid)

    def __repr__(self) -> str:
        return (f"Puzzle({self.rows}x{self.cols}, islands={self.n_islands}, "
                f"edges={self.n_edges}, crossings={len(self.crossings)})")


# ---------------------------------------------------------------------- #
# Puzzle generator (used to build the dataset in puzzles/)
# ---------------------------------------------------------------------- #
def generate_puzzle(rows: int, cols: int, n_islands: int, seed: int | None = None,
                    extra_bridge_prob: float = 0.35, double_prob: float = 0.35):
    """
    Generate a puzzle that is guaranteed to have at least one solution.

    Method: grow a random connected network of islands (each new island is
    attached to an existing one by a straight bridge over free cells), then
    optionally add extra bridges (to create loops) and upgrade some bridges
    to double bridges. The island numbers are the final degrees.

    Returns ``(puzzle, known_solution)``.
    """
    rng = random.Random(seed)
    for _attempt in range(500):
        result = _try_generate(rows, cols, n_islands, rng,
                               extra_bridge_prob, double_prob)
        if result is not None:
            return result
    raise RuntimeError("Could not generate a puzzle with these parameters; "
                       "try a larger grid or fewer islands.")


def _path_cells(a, b):
    """Cells strictly between two aligned cells."""
    (r1, c1), (r2, c2) = a, b
    if r1 == r2:
        step = 1 if c2 > c1 else -1
        return [(r1, c) for c in range(c1 + step, c2, step)]
    step = 1 if r2 > r1 else -1
    return [(r, c1) for r in range(r1 + step, r2, step)]


def _try_generate(rows, cols, n_islands, rng, extra_p, double_p):
    start = (rng.randrange(rows), rng.randrange(cols))
    islands = [start]
    island_set = {start}
    used: set[tuple[int, int]] = set()          # cells covered by a bridge
    bridges: dict[tuple, int] = {}              # (cellA, cellB) -> 1 or 2

    tries = 0
    while len(islands) < n_islands and tries < 3000:
        tries += 1
        src = rng.choice(islands)
        dr, dc = rng.choice([(0, 1), (0, -1), (1, 0), (-1, 0)])
        length = rng.randint(1, max(2, max(rows, cols) // 3))
        dst = (src[0] + dr * length, src[1] + dc * length)
        if not (0 <= dst[0] < rows and 0 <= dst[1] < cols):
            continue
        if dst in island_set or dst in used:
            continue
        between = _path_cells(src, dst)
        if any(c in island_set or c in used for c in between):
            continue
        islands.append(dst)
        island_set.add(dst)
        used.update(between)
        bridges[(src, dst)] = 1

    if len(islands) < max(2, n_islands * 3 // 4):
        return None

    # Candidate neighbour pairs in the final layout.
    pairs = []
    for (r, c) in islands:
        for cc in range(c + 1, cols):
            if (r, cc) in island_set:
                pairs.append(((r, c), (r, cc)))
                break
        for rr in range(r + 1, rows):
            if (rr, c) in island_set:
                pairs.append(((r, c), (rr, c)))
                break

    # Extra bridges create loops (the puzzle becomes less tree-like).
    for a, b in pairs:
        if (a, b) in bridges or (b, a) in bridges:
            continue
        if rng.random() < extra_p:
            between = _path_cells(a, b)
            if not any(c in used for c in between):
                bridges[(a, b)] = 1
                used.update(between)

    # Upgrade some single bridges to double bridges.
    for key in list(bridges):
        if rng.random() < double_p:
            bridges[key] = 2

    cells = {isl: 0 for isl in islands}
    for (a, b), n in bridges.items():
        cells[a] += n
        cells[b] += n
    if any(n < 1 or n > 8 for n in cells.values()):
        return None

    puzzle = Puzzle(rows, cols, cells)
    pos = {(i.row, i.col): i.id for i in puzzle.islands}
    index = {edge: e for e, edge in enumerate(puzzle.edges)}
    sol = puzzle.empty_solution()
    for (a, b), n in bridges.items():
        ia, ib = pos[a], pos[b]
        e = index.get((ia, ib), index.get((ib, ia)))
        if e is None:
            return None
        sol[e] = n
    if not puzzle.is_solved(sol):
        return None
    return puzzle, sol
