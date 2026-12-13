"""Genetic Algorithm solver and reusable evolutionary operators for Hashiwokakero."""

from __future__ import annotations

import random
import statistics
import time

from .puzzle import Puzzle

W_CAPACITY = 1
W_CROSSING = 3
W_COMPONENT = 4

SELECTION_METHODS = ("tournament", "roulette", "rank")
CROSSOVER_KINDS = ("uniform", "one_point", "two_point")
MUTATION_KINDS = ("random_reset", "step", "guided")
SURVIVOR_METHODS = ("generational", "mu_plus_lambda")


def fitness(puzzle: Puzzle, sol: list[int]) -> int:
    """Compute penalty fitness for a bridge assignment (0 means a valid solution)."""
    return (
        W_CAPACITY * puzzle.count_capacity_errors(sol)
        + W_CROSSING * puzzle.count_crossings(sol)
        + W_COMPONENT * (puzzle.count_components(sol) - 1)
    )


def random_individual(puzzle: Puzzle, rng: random.Random) -> list[int]:
    """Create a random chromosome biased toward sparser bridge counts."""
    return rng.choices((0, 1, 2), weights=(0.45, 0.35, 0.20), k=puzzle.n_edges)


def guided_individual(puzzle: Puzzle, rng: random.Random) -> list[int]:
    """Build a randomized capacity- and crossing-aware initial chromosome."""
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


def init_population(
    puzzle: Puzzle,
    size: int,
    rng: random.Random,
    guided_ratio: float = 0.5,
) -> list[list[int]]:
    """Initialize a mixed population of guided and random individuals."""
    pop = []
    for _ in range(size):
        if rng.random() < guided_ratio:
            pop.append(guided_individual(puzzle, rng))
        else:
            pop.append(random_individual(puzzle, rng))
    return pop


def tournament_selection(
    pop: list[list[int]],
    fits: list[int],
    rng: random.Random,
    k: int = 3,
) -> list[int]:
    """Select the lowest-penalty individual among k random candidates."""
    best = min(rng.sample(range(len(pop)), min(k, len(pop))), key=lambda i: fits[i])
    return pop[best][:]


def roulette_selection(
    pop: list[list[int]],
    fits: list[int],
    rng: random.Random,
) -> list[int]:
    """Select an individual with probability proportional to inverse penalty 1 / (1 + f)."""
    weights = [1.0 / (1.0 + f) for f in fits]
    idx = rng.choices(range(len(pop)), weights=weights, k=1)[0]
    return pop[idx][:]


def rank_selection(
    pop: list[list[int]],
    fits: list[int],
    rng: random.Random,
) -> list[int]:
    """Select an individual using linear rank weights (best gets weight N, worst gets 1)."""
    n = len(pop)
    order = sorted(range(n), key=lambda i: fits[i], reverse=True)
    weights = list(range(1, n + 1))
    chosen = rng.choices(order, weights=weights, k=1)[0]
    return pop[chosen][:]


def select_parent(
    pop: list[list[int]],
    fits: list[int],
    rng: random.Random,
    method: str = "tournament",
    tournament_k: int = 3,
) -> list[int]:
    """Dispatch parent selection according to method ('tournament', 'roulette', 'rank')."""
    if method == "tournament":
        return tournament_selection(pop, fits, rng, tournament_k)
    if method == "roulette":
        return roulette_selection(pop, fits, rng)
    if method == "rank":
        return rank_selection(pop, fits, rng)
    raise ValueError(f"Unknown selection_method: {method}")


def crossover(
    p1: list[int],
    p2: list[int],
    rng: random.Random,
    kind: str = "uniform",
) -> tuple[list[int], list[int]]:
    """Recombine two parents using uniform, one-point, or two-point crossover."""
    n = len(p1)
    if n < 2:
        return p1[:], p2[:]
    if kind == "one_point":
        cut = rng.randint(1, n - 1)
        return p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]
    if kind == "two_point":
        if n < 3:
            cut = rng.randint(1, n - 1)
            return p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]
        c1, c2 = sorted(rng.sample(range(1, n), 2))
        return (
            p1[:c1] + p2[c1:c2] + p1[c2:],
            p2[:c1] + p1[c1:c2] + p2[c2:],
        )
    if kind == "uniform":
        c1, c2 = p1[:], p2[:]
        for i in range(n):
            if rng.random() < 0.5:
                c1[i], c2[i] = c2[i], c1[i]
        return c1, c2
    raise ValueError("crossover kind must be 'uniform', 'one_point', or 'two_point'")


def mutate(
    sol: list[int],
    rate: float,
    rng: random.Random,
    kind: str = "random_reset",
    puzzle: Puzzle | None = None,
) -> list[int]:
    """Mutate a chromosome using random reset, +/-1 step, or constraint-guided mutation."""
    out = sol[:]
    if rate <= 0.0 or not out:
        return out

    if kind == "random_reset":
        for i in range(len(out)):
            if rng.random() < rate:
                out[i] = rng.choice([v for v in (0, 1, 2) if v != out[i]])
        return out

    if kind == "step":
        for i in range(len(out)):
            if rng.random() < rate:
                v = out[i]
                if v == 0:
                    out[i] = 1
                elif v == 2:
                    out[i] = 1
                else:
                    out[i] = rng.choice((0, 2))
        return out

    if kind == "guided":
        if puzzle is None:
            raise ValueError("guided mutation requires the puzzle instance")
        deg = puzzle.degrees(out)
        crossing_edges = set()
        for a, b in puzzle.crossings:
            if out[a] and out[b]:
                crossing_edges.add(a)
                crossing_edges.add(b)
        focus = set(crossing_edges)
        for i in range(puzzle.n_islands):
            if deg[i] != puzzle.required[i]:
                focus.update(puzzle.incident[i])

        # Concentrate mutations on violating edges while keeping a small background rate for connectivity.
        bg_rate = rate * 0.2 if focus else rate
        focus_rate = min(1.0, rate * 2.5) if focus else rate
        for e in range(len(out)):
            prob = focus_rate if e in focus else bg_rate
            if rng.random() >= prob:
                continue
            v = out[e]
            if e in crossing_edges:
                out[e] = 0
                continue
            a, b = puzzle.edges[e]
            need_a = puzzle.required[a] - deg[a]
            need_b = puzzle.required[b] - deg[b]
            if need_a > 0 and need_b > 0 and v < 2:
                nv = v + 1
            elif (need_a < 0 or need_b < 0) and v > 0:
                nv = v - 1
            else:
                nv = rng.choice([x for x in (0, 1, 2) if x != v])
            delta = nv - v
            out[e] = nv
            deg[a] += delta
            deg[b] += delta
        return out

    raise ValueError("mutation kind must be 'random_reset', 'step', or 'guided'")


def run_ga(
    puzzle: Puzzle,
    pop_size: int = 100,
    generations: int = 500,
    crossover_rate: float = 0.8,
    mutation_rate: float | None = None,
    seed: int | None = None,
    callback=None,
    selection_method: str = "tournament",
    crossover_kind: str = "uniform",
    mutation_kind: str = "random_reset",
    survivor_method: str = "generational",
    tournament_k: int = 3,
    elite_count: int = 2,
    time_limit: float | None = None,
    guided_ratio: float = 0.5,
):
    """Run the Genetic Algorithm and return (best_solution, stats)."""
    if selection_method not in SELECTION_METHODS:
        raise ValueError(f"selection_method must be one of {SELECTION_METHODS}")
    if crossover_kind not in CROSSOVER_KINDS:
        raise ValueError(f"crossover_kind must be one of {CROSSOVER_KINDS}")
    if mutation_kind not in MUTATION_KINDS:
        raise ValueError(f"mutation_kind must be one of {MUTATION_KINDS}")
    if survivor_method not in SURVIVOR_METHODS:
        raise ValueError(f"survivor_method must be one of {SURVIVOR_METHODS}")

    rng = random.Random(seed)
    start = time.perf_counter()
    if mutation_rate is None:
        mutation_rate = 1.0 / max(1, puzzle.n_edges)
    elites = max(0, min(elite_count, pop_size))

    pop = init_population(puzzle, pop_size, rng, guided_ratio)
    fits = [fitness(puzzle, s) for s in pop]
    evaluations = pop_size
    history: list[int] = []
    avg_history: list[float] = []

    best, best_fit = None, None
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
                offspring.append(child)
                offspring_fits.append(fitness(puzzle, child))
                evaluations += 1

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
    }
    return best, stats
