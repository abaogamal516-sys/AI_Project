"""Memetic Algorithm combining the Genetic Algorithm with targeted local search."""

from __future__ import annotations

import random
import statistics
import time

from .genetic import (
    CROSSOVER_KINDS,
    MUTATION_KINDS,
    SELECTION_METHODS,
    SURVIVOR_METHODS,
    crossover,
    fitness,
    init_population,
    mutate,
    select_parent,
)
from .puzzle import Puzzle

LS_STRATEGIES = ("steepest", "first_improvement")
LEARNING_MODES = ("lamarckian", "baldwinian")


def _focus_edges(puzzle: Puzzle, sol: list[int]) -> list[int]:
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


def _single_move(puzzle: Puzzle, cur: list[int], cur_fit: int, focus: list[int], first_improvement: bool):
    best_move, best_fit = None, cur_fit
    evals = 0
    for e in focus:
        old = cur[e]
        for v in (0, 1, 2):
            if v == old:
                continue
            cur[e] = v
            f = fitness(puzzle, cur)
            evals += 1
            if f < best_fit:
                best_fit, best_move = f, (((e, v),), f)
                if first_improvement:
                    cur[e] = old
                    return best_move, evals
        cur[e] = old
    return best_move, evals


def _pair_move(puzzle: Puzzle, cur: list[int], cur_fit: int, focus: list[int], first_improvement: bool):
    best_move, best_fit = None, cur_fit
    evals = 0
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
                    evals += 1
                    if f < best_fit:
                        best_fit, best_move = f, (((e1, v1), (e2, v2)), f)
                        if first_improvement:
                            cur[e2] = old2
                            cur[e1] = old1
                            return best_move, evals
                cur[e2] = old2
        cur[e1] = old1
    return best_move, evals


def local_search(
    puzzle: Puzzle,
    sol: list[int],
    rng: random.Random,
    max_steps: int = 10,
    strategy: str = "steepest",
    init_fit: int | None = None,
    return_stats: bool = False,
):
    """Improve a chromosome using steepest-descent or first-improvement hill climbing."""
    if strategy not in LS_STRATEGIES:
        raise ValueError(f"strategy must be one of {LS_STRATEGIES}")
    first_imp = strategy == "first_improvement"
    cur = sol[:]
    if init_fit is None:
        cur_fit = fitness(puzzle, cur)
        evals = 1
    else:
        cur_fit = init_fit
        evals = 0

    for _ in range(max_steps):
        if cur_fit == 0:
            break
        focus = _focus_edges(puzzle, cur)
        rng.shuffle(focus)
        move, used = _single_move(puzzle, cur, cur_fit, focus, first_imp)
        evals += used
        if move is None:
            move, used = _pair_move(puzzle, cur, cur_fit, focus, first_imp)
            evals += used
        if move is None:
            break
        changes, cur_fit = move
        for e, v in changes:
            cur[e] = v

    if return_stats:
        return cur, cur_fit, evals
    return cur


def run_ma(
    puzzle: Puzzle,
    pop_size: int = 50,
    generations: int = 200,
    crossover_rate: float = 0.8,
    mutation_rate: float | None = None,
    local_search_rate: float = 0.3,
    local_search_steps: int = 10,
    seed: int | None = None,
    callback=None,
    selection_method: str = "tournament",
    crossover_kind: str = "uniform",
    mutation_kind: str = "random_reset",
    survivor_method: str = "generational",
    ls_strategy: str = "steepest",
    learning_mode: str = "lamarckian",
    tournament_k: int = 3,
    elite_count: int = 2,
    time_limit: float | None = None,
    guided_ratio: float = 0.5,
):
    """Run the Memetic Algorithm and return (best_solution, stats)."""
    if selection_method not in SELECTION_METHODS:
        raise ValueError(f"selection_method must be one of {SELECTION_METHODS}")
    if crossover_kind not in CROSSOVER_KINDS:
        raise ValueError(f"crossover_kind must be one of {CROSSOVER_KINDS}")
    if mutation_kind not in MUTATION_KINDS:
        raise ValueError(f"mutation_kind must be one of {MUTATION_KINDS}")
    if survivor_method not in SURVIVOR_METHODS:
        raise ValueError(f"survivor_method must be one of {SURVIVOR_METHODS}")
    if ls_strategy not in LS_STRATEGIES:
        raise ValueError(f"ls_strategy must be one of {LS_STRATEGIES}")
    if learning_mode not in LEARNING_MODES:
        raise ValueError(f"learning_mode must be one of {LEARNING_MODES}")

    rng = random.Random(seed)
    start = time.perf_counter()
    if mutation_rate is None:
        mutation_rate = 1.0 / max(1, puzzle.n_edges)
    elites = max(0, min(elite_count, pop_size))

    local_searches = 0
    evaluations = 0
    best: list[int] | None = None
    best_fit: int | None = None

    def evaluate_and_learn(ind: list[int]) -> tuple[list[int], int]:
        nonlocal local_searches, evaluations, best, best_fit
        f = fitness(puzzle, ind)
        evaluations += 1
        if rng.random() < local_search_rate:
            local_searches += 1
            improved, imp_fit, used = local_search(
                puzzle, ind, rng, local_search_steps,
                strategy=ls_strategy, init_fit=f, return_stats=True,
            )
            evaluations += used
            if best_fit is None or imp_fit < best_fit:
                best, best_fit = improved[:], imp_fit
            if learning_mode == "lamarckian":
                return improved, imp_fit
            # Baldwinian learning keeps the original genotype while using the learned fitness.
            return ind, imp_fit
        if best_fit is None or f < best_fit:
            best, best_fit = ind[:], f
        return ind, f

    pop: list[list[int]] = []
    fits: list[int] = []
    for ind in init_population(puzzle, pop_size, rng, guided_ratio):
        stored, f = evaluate_and_learn(ind)
        pop.append(stored)
        fits.append(f)

    history: list[int] = []
    avg_history: list[float] = []
    gen = 0
    for gen in range(generations + 1):
        i_best = min(range(pop_size), key=lambda i: fits[i])
        if best_fit is None or fits[i_best] < best_fit:
            best, best_fit = pop[i_best][:], fits[i_best]
        mean_fit = round(statistics.mean(fits), 3)
        history.append(best_fit)
        avg_history.append(mean_fit)
        if callback:
            callback(
                best[:],
                {"generation": gen, "fitness": best_fit, "mean_fitness": mean_fit},
            )
        if best_fit == 0 or gen == generations:
            break
        if time_limit is not None and time.perf_counter() - start > time_limit:
            break

        offspring: list[list[int]] = []
        offspring_fits: list[int] = []
        target = pop_size if survivor_method == "mu_plus_lambda" else pop_size - elites
        while len(offspring) < target:
            p1 = select_parent(pop, fits, rng, selection_method, tournament_k)
            p2 = select_parent(pop, fits, rng, selection_method, tournament_k)
            if rng.random() < crossover_rate:
                c1, c2 = crossover(p1, p2, rng, crossover_kind)
            else:
                c1, c2 = p1, p2
            for child in (c1, c2):
                if len(offspring) >= target:
                    break
                child = mutate(child, mutation_rate, rng, mutation_kind, puzzle)
                stored, f = evaluate_and_learn(child)
                offspring.append(stored)
                offspring_fits.append(f)

        if survivor_method == "mu_plus_lambda":
            pool_pop = pop + offspring
            pool_fits = fits + offspring_fits
            order = sorted(range(len(pool_pop)), key=lambda i: pool_fits[i])[:pop_size]
            pop = [pool_pop[i][:] for i in order]
            fits = [pool_fits[i] for i in order]
        else:
            order = sorted(range(pop_size), key=lambda i: fits[i])
            pop = [pop[i][:] for i in order[:elites]] + offspring
            fits = [fits[i] for i in order[:elites]] + offspring_fits

    stats = {
        "solved": best_fit == 0,
        "generations": gen,
        "time": time.perf_counter() - start,
        "evaluations": evaluations,
        "best_fitness": best_fit,
        "history": history,
        "avg_history": avg_history,
        "local_searches": local_searches,
    }
    return best, stats
