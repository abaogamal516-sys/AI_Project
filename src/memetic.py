"""
memetic.py
==========
Memetic Algorithm (MA) = Genetic Algorithm + Local Search.

Every offspring produced by crossover and mutation may first "learn" by
running a short steepest-descent local search on its own chromosome before it
joins the next generation (Lamarckian learning: the improved chromosome
replaces the original one).

The GA operators are imported from genetic.py, so the only new ingredient
compared with the GA is :func:`local_search`.
"""

from __future__ import annotations

import random
import time

from .genetic import (crossover, fitness, init_population, mutate,
                      tournament_selection)
from .puzzle import Puzzle


# ---------------------------------------------------------------------- #
# Local search
# ---------------------------------------------------------------------- #
def _focus_edges(puzzle: Puzzle, sol: list[int]) -> list[int]:
    """
    Edges worth changing: those touching an island whose bridge count is wrong,
    and those involved in a crossing. Restricting the neighbourhood to these
    edges keeps every local-search step cheap.
    """
    deg = puzzle.degrees(sol)
    focus = set()
    for i in range(puzzle.n_islands):
        if deg[i] != puzzle.required[i]:
            focus.update(puzzle.incident[i])
    for a, b in puzzle.crossings:
        if sol[a] and sol[b]:
            focus.add(a)
            focus.add(b)
    return sorted(focus)


def _best_single_move(puzzle, cur, cur_fit, focus):
    """Best strictly improving single-gene change, or None."""
    best_move, best_fit = None, cur_fit
    for e in focus:
        old = cur[e]
        for v in (0, 1, 2):
            if v == old:
                continue
            cur[e] = v
            f = fitness(puzzle, cur)
            if f < best_fit:
                best_fit, best_move = f, (((e, v),), f)
        cur[e] = old
    return best_move


def _best_pair_move(puzzle, cur, cur_fit, focus):
    """
    Best strictly improving change of two *neighbouring* edges (edges that share
    an island). A single change often cannot escape a local optimum: e.g. adding
    a bridge to a short island overfills its neighbour, which needs a second
    change next to it. Only used when no single change helps.
    """
    best_move, best_fit = None, cur_fit
    for e1 in focus:
        a, b = puzzle.edges[e1]
        neighbours = {f for i in (a, b) for f in puzzle.incident[i] if f != e1}
        old1 = cur[e1]
        for e2 in neighbours:
            old2 = cur[e2]
            for v1 in (0, 1, 2):
                if v1 == old1:
                    continue
                cur[e1] = v1
                for v2 in (0, 1, 2):
                    if v2 == old2:
                        continue
                    cur[e2] = v2
                    f = fitness(puzzle, cur)
                    if f < best_fit:
                        best_fit, best_move = f, (((e1, v1), (e2, v2)), f)
                cur[e2] = old2
        cur[e1] = old1
    return best_move


def local_search(puzzle: Puzzle, sol: list[int], rng: random.Random,
                 max_steps: int = 10) -> list[int]:
    """
    Steepest-descent hill climbing.

    Each step applies the best strictly improving single-gene change on the
    focus edges. If no single change improves the fitness, pairs of
    neighbouring edges are tried before giving up. The search stops after
    ``max_steps`` steps or at a local optimum.
    Returns the improved copy; the input list is not modified.
    """
    cur = sol[:]
    cur_fit = fitness(puzzle, cur)
    for _ in range(max_steps):
        if cur_fit == 0:
            break
        focus = _focus_edges(puzzle, cur)
        rng.shuffle(focus)                       # random tie-breaking
        move = _best_single_move(puzzle, cur, cur_fit, focus)
        if move is None:
            move = _best_pair_move(puzzle, cur, cur_fit, focus)
        if move is None:
            break
        changes, cur_fit = move
        for e, v in changes:
            cur[e] = v
    return cur


# ---------------------------------------------------------------------- #
# Main loop
# ---------------------------------------------------------------------- #
def run_ma(puzzle: Puzzle, pop_size: int = 50, generations: int = 200,
           crossover_rate: float = 0.8, mutation_rate: float | None = None,
           local_search_rate: float = 0.3, local_search_steps: int = 10,
           seed: int | None = None, callback=None,
           crossover_kind: str = "uniform", tournament_k: int = 3,
           elite_count: int = 2, time_limit: float | None = None,
           guided_ratio: float = 0.5):
    """
    Run the Memetic Algorithm. Same interface and return value as ``run_ga``,
    plus:

    local_search_rate  : probability that an individual is improved by local search
    local_search_steps : maximum hill-climbing steps per improvement

    Returns ``(best_solution, stats)``; stats additionally contains
    ``"local_searches"`` (how many individuals were improved).
    """
    rng = random.Random(seed)
    start = time.perf_counter()
    if mutation_rate is None:
        mutation_rate = 1.0 / max(1, puzzle.n_edges)

    local_searches = 0

    def learn(ind: list[int]) -> list[int]:
        nonlocal local_searches
        if rng.random() < local_search_rate:
            local_searches += 1
            return local_search(puzzle, ind, rng, local_search_steps)
        return ind

    pop = [learn(ind) for ind in init_population(puzzle, pop_size, rng, guided_ratio)]
    fits = [fitness(puzzle, s) for s in pop]
    evaluations = pop_size
    history: list[int] = []

    best, best_fit = None, None
    gen = 0
    for gen in range(generations + 1):
        i_best = min(range(pop_size), key=lambda i: fits[i])
        if best_fit is None or fits[i_best] < best_fit:
            best, best_fit = pop[i_best][:], fits[i_best]
        history.append(best_fit)
        if callback:
            callback(best[:], {"generation": gen, "fitness": best_fit})
        if best_fit == 0 or gen == generations:
            break
        if time_limit is not None and time.perf_counter() - start > time_limit:
            break

        order = sorted(range(pop_size), key=lambda i: fits[i])
        new_pop = [pop[i][:] for i in order[:elite_count]]
        new_fits = [fits[i] for i in order[:elite_count]]
        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, fits, rng, tournament_k)
            p2 = tournament_selection(pop, fits, rng, tournament_k)
            if rng.random() < crossover_rate:
                c1, c2 = crossover(p1, p2, rng, crossover_kind)
            else:
                c1, c2 = p1, p2
            for child in (c1, c2):
                if len(new_pop) >= pop_size:
                    break
                child = mutate(child, mutation_rate, rng)
                child = learn(child)                 # <- the "meme"
                new_pop.append(child)
                new_fits.append(fitness(puzzle, child))
                evaluations += 1
        pop, fits = new_pop, new_fits

    stats = {
        "solved": best_fit == 0,
        "generations": gen,
        "time": time.perf_counter() - start,
        "evaluations": evaluations,
        "best_fitness": best_fit,
        "history": history,
        "local_searches": local_searches,
    }
    return best, stats
