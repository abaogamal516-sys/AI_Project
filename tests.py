"""
tests.py - automatic checks for the solver.   Run with:   python tests.py
"""

import os
import random
import unittest

from src.backtracking import solve_backtracking
from src.genetic import (crossover, fitness, init_population, mutate,
                         run_ga, tournament_selection)
from src.memetic import local_search, run_ma
from src.puzzle import Puzzle, generate_puzzle

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = "2 . . 3\n. . . .\n. . . 1\n"
CROSS = ". 1 .\n1 . 1\n. 1 .\n"          # the two straight bridges would cross


class PuzzleTests(unittest.TestCase):
    def test_parse_and_edges(self):
        p = Puzzle.from_text(TINY)
        self.assertEqual((p.rows, p.cols, p.n_islands), (3, 4, 3))
        self.assertEqual(p.edges, [(0, 1), (1, 2)])

    def test_comments_and_bad_input(self):
        self.assertEqual(Puzzle.from_text("# c\n1 . 1\n").n_islands, 2)
        with self.assertRaises(ValueError):
            Puzzle.from_text("1 . 1\n1 .\n")          # ragged rows
        with self.assertRaises(ValueError):
            Puzzle.from_text("1 x 1\n")                # bad symbol
        with self.assertRaises(ValueError):
            Puzzle.from_text("9 . 1\n")                # number too large
        with self.assertRaises(ValueError):
            Puzzle.from_text("\n# nothing\n")

    def test_is_solved(self):
        p = Puzzle.from_text(TINY)
        self.assertTrue(p.is_solved([2, 1]))
        self.assertFalse(p.is_solved([1, 1]))
        self.assertFalse(p.is_solved([0, 0]))
        self.assertFalse(p.is_solved([3, 1]))          # more than two bridges
        self.assertFalse(p.is_solved([2]))             # wrong length

    def test_crossing_detection(self):
        p = Puzzle.from_text(CROSS)
        self.assertEqual(len(p.crossings), 1)
        self.assertEqual(p.count_crossings([1, 1]), 1)
        self.assertEqual(p.count_crossings([1, 0]), 0)
        self.assertFalse(p.is_solved([1, 1]))

    def test_connectivity_detection(self):
        # Four corner islands. Building only the two horizontal bridges gives every
        # island exactly one bridge (capacity OK) but leaves two separate networks.
        p = Puzzle.from_text("1 . 1\n. . .\n1 . 1\n")
        self.assertEqual(p.n_edges, 4)
        built = [1 if p.is_horizontal(e) else 0 for e in range(p.n_edges)]
        self.assertEqual(p.count_capacity_errors(built), 0)
        self.assertEqual(p.count_crossings(built), 0)
        self.assertEqual(p.count_components(built), 2)
        self.assertFalse(p.is_solved(built))

    def test_round_trip_text(self):
        p = Puzzle.from_text(TINY)
        q = Puzzle.from_text(p.to_text())
        self.assertEqual([i.required for i in p.islands], [i.required for i in q.islands])

    def test_generator_makes_solvable_puzzles(self):
        for seed in range(10):
            puzzle, known = generate_puzzle(9, 9, 16, seed=seed)
            self.assertTrue(puzzle.is_solved(known))

    def test_dataset_files_load(self):
        for name in ("tiny", "easy", "medium", "hard"):
            Puzzle.from_file(os.path.join(HERE, "puzzles", f"{name}.txt"))


class BacktrackingTests(unittest.TestCase):
    def test_tiny(self):
        p = Puzzle.from_text(TINY)
        sol, stats = solve_backtracking(p)
        self.assertEqual(sol, [2, 1])
        self.assertTrue(stats["solved"])

    def test_unsolvable_cases(self):
        for text in ("3 . 1\n", CROSS, "1 . 1 . 1\n"):
            sol, stats = solve_backtracking(Puzzle.from_text(text))
            self.assertIsNone(sol, text)
            self.assertFalse(stats["timed_out"])

    def test_solves_all_dataset_files(self):
        for name in ("easy", "medium", "hard"):
            p = Puzzle.from_file(os.path.join(HERE, "puzzles", f"{name}.txt"))
            sol, _ = solve_backtracking(p, timeout=30)
            self.assertTrue(p.is_solved(sol), name)

    def test_random_puzzles(self):
        for seed in range(15):
            p, _ = generate_puzzle(9, 9, 16, seed=seed)
            sol, _ = solve_backtracking(p, timeout=30)
            self.assertTrue(p.is_solved(sol), seed)

    def test_basic_mode_agrees_on_small_puzzle(self):
        p, _ = generate_puzzle(7, 7, 10, seed=3)
        sol, _ = solve_backtracking(p, mode="basic")
        self.assertTrue(p.is_solved(sol))

    def test_timeout_is_respected(self):
        p, _ = generate_puzzle(20, 20, 80, seed=1)
        _, stats = solve_backtracking(p, timeout=0.2, mode="basic")
        self.assertLess(stats["time"], 2)


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.p, self.known = generate_puzzle(10, 10, 22, seed=1)
        self.rng = random.Random(0)

    def test_fitness_zero_only_for_solutions(self):
        self.assertEqual(fitness(self.p, self.known), 0)
        self.assertGreater(fitness(self.p, self.p.empty_solution()), 0)

    def test_operators_keep_valid_chromosomes(self):
        pop = init_population(self.p, 20, self.rng)
        for ind in pop:
            self.assertEqual(len(ind), self.p.n_edges)
            self.assertTrue(all(g in (0, 1, 2) for g in ind))
        a, b = pop[0], pop[1]
        for kind in ("uniform", "one_point"):
            c1, c2 = crossover(a, b, self.rng, kind)
            self.assertEqual(len(c1), len(a))
            self.assertTrue(all(g in (0, 1, 2) for g in c1 + c2))
        m = mutate(a, 1.0, self.rng)
        self.assertTrue(all(x != y for x, y in zip(a, m)))
        self.assertEqual(mutate(a, 0.0, self.rng), a)
        fits = [fitness(self.p, s) for s in pop]
        self.assertIn(tournament_selection(pop, fits, self.rng), pop)

    def test_local_search_never_worsens(self):
        for ind in init_population(self.p, 15, self.rng, guided_ratio=0.0):
            better = local_search(self.p, ind, self.rng, 10)
            self.assertLessEqual(fitness(self.p, better), fitness(self.p, ind))

    def test_reproducible_with_seed(self):
        s1, st1 = run_ga(self.p, pop_size=30, generations=30, seed=7)
        s2, st2 = run_ga(self.p, pop_size=30, generations=30, seed=7)
        self.assertEqual(s1, s2)
        self.assertEqual(st1["history"], st2["history"])

    def test_history_never_increases(self):
        _, st = run_ga(self.p, pop_size=30, generations=40, seed=2)
        self.assertTrue(all(b <= a for a, b in zip(st["history"], st["history"][1:])))

    def test_ga_and_ma_solve_the_easy_file(self):
        p = Puzzle.from_file(os.path.join(HERE, "puzzles", "easy.txt"))
        for fn in (run_ga, run_ma):
            sol, stats = fn(p, seed=1, time_limit=20)
            self.assertTrue(stats["solved"])
            self.assertTrue(p.is_solved(sol))

    def test_ma_solves_a_medium_puzzle(self):
        p = Puzzle.from_file(os.path.join(HERE, "puzzles", "medium.txt"))
        sol, stats = run_ma(p, seed=1000, time_limit=30)
        self.assertTrue(p.is_solved(sol))

    def test_callback_is_called(self):
        calls = []
        run_ga(self.p, pop_size=10, generations=5, seed=1,
               callback=lambda s, info: calls.append(info["generation"]))
        self.assertEqual(calls[0], 0)
        self.assertGreaterEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
