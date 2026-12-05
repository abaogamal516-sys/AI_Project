"""
backtracking.py
===============
Exact solver for Hashiwokakero based on depth-first Backtracking Search.

The search assigns a value 0, 1 or 2 to every candidate edge, one edge at a
time, and undoes (backtracks) an assignment as soon as it can prove that no
complete solution can extend it.

Pruning rules (mode="full")
---------------------------
P1  Capacity upper bound : an island can never have more bridges than its number.
P2  Capacity lower bound : bridges built + the most the still-open edges could
                           add (2 each) must reach the island's number.
P3  Crossing             : an edge crossing an already built bridge is forced to 0.
P4  Connectivity         : the islands must still be able to form one network
                           using built bridges plus edges that are still open
                           (not blocked, both end-points not yet full).

mode="basic" keeps only P1 and P3 and checks the rest at the leaves. It exists
so the experiments can show how much P2 and P4 reduce the search effort.
"""

from __future__ import annotations

import time

from .puzzle import Puzzle


class _Timeout(Exception):
    pass


class _Search:
    def __init__(self, puzzle: Puzzle, timeout: float, callback, mode: str):
        self.p = puzzle
        self.timeout = timeout
        self.callback = callback
        self.full = mode == "full"
        self.nodes = 0
        self.start = time.perf_counter()

        n, m = puzzle.n_islands, puzzle.n_edges
        self.val = [-1] * m                       # -1 = not decided yet
        self.blocked = [0] * m                    # how many built bridges cross it
        self.deg = [0] * n                        # bridges built per island
        # pot[i] = most bridges island i could still gain from open edges
        self.pot = [2 * len(puzzle.incident[i]) for i in range(n)]
        self.order = self._edge_order() if self.full else list(range(m))

    # -------------------------------------------------------------- order --
    def _edge_order(self) -> list[int]:
        """
        Most-constrained-first: islands whose number is large compared to the
        number of neighbours they have are decided first, because their
        bridges are (almost) forced.
        """
        p = self.p
        tight = [
            p.required[i] / (2 * max(1, len(p.incident[i]))) for i in range(p.n_islands)
        ]
        islands = sorted(range(p.n_islands), key=lambda i: (-tight[i], i))
        seen, order = set(), []
        for i in islands:
            for e in sorted(p.incident[i], key=lambda e: -max(
                    tight[p.edges[e][0]], tight[p.edges[e][1]])):
                if e not in seen:
                    seen.add(e)
                    order.append(e)
        return order

    # -------------------------------------------------------------- checks --
    def _island_ok(self, i: int) -> bool:
        if self.deg[i] > self.p.required[i]:
            return False
        if self.full and self.deg[i] + self.pot[i] < self.p.required[i]:
            return False
        return True

    def _still_connected(self) -> bool:
        """P4: can all islands still end up in one network?"""
        p, val, blocked, deg = self.p, self.val, self.blocked, self.deg
        adj: list[list[int]] = [[] for _ in range(p.n_islands)]
        for e, (a, b) in enumerate(p.edges):
            v = val[e]
            if v > 0 or (v == -1 and blocked[e] == 0
                         and deg[a] < p.required[a] and deg[b] < p.required[b]):
                adj[a].append(b)
                adj[b].append(a)
        seen = [False] * p.n_islands
        stack = [0]
        seen[0] = True
        count = 1
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if not seen[y]:
                    seen[y] = True
                    count += 1
                    stack.append(y)
        return count == p.n_islands

    # ---------------------------------------------------------------- dfs --
    def dfs(self, k: int) -> bool:
        p = self.p
        if k == p.n_edges:
            return p.is_solved([max(v, 0) for v in self.val])

        e = self.order[k]
        a, b = p.edges[e]
        room = min(p.required[a] - self.deg[a], p.required[b] - self.deg[b])
        if self.blocked[e]:
            candidates = (0,)
        else:
            candidates = tuple(v for v in (2, 1, 0) if v <= room)

        for v in candidates:
            self.nodes += 1
            if self.nodes & 255 == 0:
                if time.perf_counter() - self.start > self.timeout:
                    raise _Timeout
            if self.callback and self.nodes % 500 == 0:
                self.callback([max(x, 0) for x in self.val],
                              {"nodes": self.nodes})

            # ---- apply -------------------------------------------------
            was_blocked = self.blocked[e] > 0
            self.val[e] = v
            if not was_blocked:
                self.pot[a] -= 2
                self.pot[b] -= 2
            self.deg[a] += v
            self.deg[b] += v
            newly_blocked = []
            if v:
                for f in p.cross_map[e]:
                    self.blocked[f] += 1
                    if self.val[f] == -1 and self.blocked[f] == 1:
                        fa, fb = p.edges[f]
                        self.pot[fa] -= 2
                        self.pot[fb] -= 2
                        newly_blocked.append(f)

            # ---- test --------------------------------------------------
            ok = self._island_ok(a) and self._island_ok(b)
            if ok:
                for f in newly_blocked:
                    fa, fb = p.edges[f]
                    if not (self._island_ok(fa) and self._island_ok(fb)):
                        ok = False
                        break
            if ok and self.full and not self._still_connected():
                ok = False
            if ok and self.dfs(k + 1):
                return True

            # ---- undo --------------------------------------------------
            if v:
                for f in p.cross_map[e]:
                    if self.val[f] == -1 and self.blocked[f] == 1:
                        fa, fb = p.edges[f]
                        self.pot[fa] += 2
                        self.pot[fb] += 2
                    self.blocked[f] -= 1
            self.deg[a] -= v
            self.deg[b] -= v
            if not was_blocked:
                self.pot[a] += 2
                self.pot[b] += 2
            self.val[e] = -1
        return False


def solve_backtracking(puzzle: Puzzle, timeout: float = 60, callback=None,
                       mode: str = "full"):
    """
    Solve ``puzzle`` with backtracking search.

    Parameters
    ----------
    timeout  : seconds before giving up (the search is exponential in the worst case)
    callback : optional ``callback(partial_solution, info_dict)`` for live display
    mode     : "full" (all pruning rules) or "basic" (capacity upper bound + crossings)

    Returns
    -------
    (solution, stats)
        solution : list of 0/1/2, or None when unsolved / timed out
        stats    : {"solved": bool, "nodes": int, "time": float, "timed_out": bool}
    """
    if mode not in ("full", "basic"):
        raise ValueError("mode must be 'full' or 'basic'")
    search = _Search(puzzle, timeout, callback, mode)
    solution, timed_out = None, False
    try:
        if search.dfs(0):
            solution = [max(v, 0) for v in search.val]
    except _Timeout:
        timed_out = True
    elapsed = time.perf_counter() - search.start
    stats = {
        "solved": solution is not None,
        "nodes": search.nodes,
        "time": elapsed,
        "timed_out": timed_out,
    }
    return solution, stats
