"""
genetic.py
==========
Genetic Algorithm (GA) for Hashiwokakero.

Chromosome  : list of ints in {0, 1, 2}, one gene per candidate edge
              (same encoding as every other solver in this project).
Fitness     : a *penalty* - lower is better, 0 means the puzzle is solved.
Operators   : tournament selection, uniform / one-point crossover,
              per-gene mutation, elitism.

The operators are plain module-level functions so that the Memetic Algorithm
(memetic.py) can reuse them without duplicating code.
"""

from __future__ import annotations

import random
import time

from .puzzle import Puzzle

# Penalty weights. Capacity errors are the most frequent and the easiest to
# fix, so they weigh least; a disconnected network is the hardest violation.
W_CAPACITY = 1
W_CROSSING = 3
W_COMPONENT = 4


# ---------------------------------------------------------------------- #
# Fitness
# ---------------------------------------------------------------------- #
def fitness(puzzle: Puzzle, sol: list[int]) -> int:
    """
    Penalty of a candidate solution (lower is better, 0 == solved).

        capacity   : sum over islands of |bridges - number|
        crossings  : number of crossing bridge pairs
        components : (number of separate networks) - 1
    """
    return (
        W_CAPACITY * puzzle.count_capacity_errors(sol)
        + W_CROSSING * puzzle.count_crossings(sol)
        + W_COMPONENT * (puzzle.count_components(sol) - 1)
    )


# ---------------------------------------------------------------------- #
# Population initialisation
# ---------------------------------------------------------------------- #
def random_individual(puzzle: Puzzle, rng: random.Random) -> list[int]:
    """Completely random chromosome (0 is more likely than 1, 1 than 2)."""
    return rng.choices((0, 1, 2), weights=(0.45, 0.35, 0.20), k=puzzle.n_edges)


def guided_individual(puzzle: Puzzle, rng: random.Random) -> list[int]:
    """
    Randomised greedy construction: visit the islands in random order and add
    bridges (never crossing an existing one) until the island's number is met.
    The result respects capacity and crossings as far as possible; connectivity
    is left to the evolution.
    """
    sol = [0] * puzzle.n_edges
    deg = [0] * puzzle.n_islands
    islands = list(range(puzzle.n_islands))
    rng.shuffle(islands)
    for i in islands:
        while deg[i] < puzzle.required[i]:
            options = []
            for e in puzzle.incident[i]:
                if sol[e] >= 2:
                    continue
                a, b = puzzle.edges[e]
                other = b if a == i else a
                if deg[other] >= puzzle.required[other]:
                    continue
                if sol[e] == 0 and any(sol[f] for f in puzzle.cross_map[e]):
                    continue
                options.append(e)
            if not options:
                break
            e = rng.choice(options)
            a, b = puzzle.edges[e]
            sol[e] += 1
            deg[a] += 1
            deg[b] += 1
    return sol


def init_population(puzzle: Puzzle, size: int, rng: random.Random,
                    guided_ratio: float = 0.5) -> list[list[int]]:
    """Mix of guided and purely random individuals (keeps diversity)."""
    pop = []
    for _ in range(size):
        if rng.random() < guided_ratio:
            pop.append(guided_individual(puzzle, rng))
        else:
            pop.append(random_individual(puzzle, rng))
    return pop


# ---------------------------------------------------------------------- #
# Genetic operators
# ---------------------------------------------------------------------- #
def tournament_selection(pop: list[list[int]], fits: list[int],
                         rng: random.Random, k: int = 3) -> list[int]:
    """Pick k random individuals and return (a copy of) the fittest one."""
    best = min(rng.sample(range(len(pop)), min(k, len(pop))), key=lambda i: fits[i])
    return pop[best][:]


def crossover(p1: list[int], p2: list[int], rng: random.Random,
              kind: str = "uniform") -> tuple[list[int], list[int]]:
    """Return two children. kind = 'uniform' or 'one_point'."""
    n = len(p1)
    if n < 2:
        return p1[:], p2[:]
    if kind == "one_point":
        cut = rng.randint(1, n - 1)
        return p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]
    if kind == "uniform":
        c1, c2 = p1[:], p2[:]
        for i in range(n):
            if rng.random() < 0.5:
                c1[i], c2[i] = c2[i], c1[i]
        return c1, c2
    raise ValueError("crossover kind must be 'uniform' or 'one_point'")


def mutate(sol: list[int], rate: float, rng: random.Random) -> list[int]:
    """Each gene changes to a different value in {0,1,2} with probability ``rate``."""
    out = sol[:]
    for i in range(len(out)):
        if rng.random() < rate:
            out[i] = rng.choice([v for v in (0, 1, 2) if v != out[i]])
    return out


# ---------------------------------------------------------------------- #
# Main loop
# ---------------------------------------------------------------------- #
def run_ga(puzzle: Puzzle, pop_size: int = 100, generations: int = 500,
           crossover_rate: float = 0.8, mutation_rate: float | None = None,
           seed: int | None = None, callback=None,
           crossover_kind: str = "uniform", tournament_k: int = 3,
           elite_count: int = 2, time_limit: float | None = None,
           guided_ratio: float = 0.5):
    """
    Run the Genetic Algorithm.

    Parameters
    ----------
    mutation_rate : per-gene probability. ``None`` -> 1 / number_of_edges
                    (on average one gene mutates per child).
    callback      : ``callback(best_solution, info)`` called every generation,
                    ``info = {"generation": g, "fitness": f}``
    time_limit    : optional wall-clock limit in seconds.
    guided_ratio  : share of the initial population built by the greedy
                    constructor (the rest is purely random).

    Returns
    -------
    (best_solution, stats)
        stats = {"solved", "generations", "time", "evaluations",
                 "best_fitness", "history"}  (history = best fitness per generation)
    """
    rng = random.Random(seed)
    start = time.perf_counter()
    if mutation_rate is None:
        mutation_rate = 1.0 / max(1, puzzle.n_edges)

    pop = init_population(puzzle, pop_size, rng, guided_ratio)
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

        # ---- next generation ------------------------------------------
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
    }
    return best, stats
