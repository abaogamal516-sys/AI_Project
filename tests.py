"""Unit tests for the Hashiwokakero puzzle engine, solvers, and UI helpers."""

import os
import random
import unittest

from src.backtracking import solve_backtracking
from src.genetic import (
    crossover,
    fitness,
    init_population,
    mutate,
    rank_selection,
    roulette_selection,
    run_ga,
    select_parent,
    tournament_selection,
)
from src.memetic import local_search, run_ma
from src.puzzle import Puzzle, generate_puzzle
from src.ui import bridge_lines, cell_at, island_state

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = "2 . . 3\n. . . .\n. . . 1\n"
CROSS = ". 1 .\n1 . 1\n. 1 .\n"


class PuzzleTests(unittest.TestCase):
    def test_parse_and_edges(self):
        p = Puzzle.from_text(TINY)
        self.assertEqual((p.rows, p.cols, p.n_islands), (3, 4, 3))
        self.assertEqual(p.edges, [(0, 1), (1, 2)])

    def test_comments_and_bad_input(self):
        self.assertEqual(Puzzle.from_text("# comment\n1 . 1\n").n_islands, 2)
        with self.assertRaises(ValueError):
            Puzzle.from_text("1 . 1\n1 .\n")
        with self.assertRaises(ValueError):
            Puzzle.from_text("1 x 1\n")
        with self.assertRaises(ValueError):
            Puzzle.from_text("9 . 1\n")
        with self.assertRaises(ValueError):
            Puzzle.from_text("\n# empty\n")

    def test_is_solved(self):
        p = Puzzle.from_text(TINY)
        self.assertTrue(p.is_solved([2, 1]))
        self.assertFalse(p.is_solved([1, 1]))
        self.assertFalse(p.is_solved([0, 0]))
        self.assertFalse(p.is_solved([3, 1]))
        self.assertFalse(p.is_solved([2]))

    def test_crossing_detection(self):
        p = Puzzle.from_text(CROSS)
        self.assertEqual(len(p.crossings), 1)
        self.assertEqual(p.count_crossings([1, 1]), 1)
        self.assertEqual(p.count_crossings([1, 0]), 0)
        self.assertFalse(p.is_solved([1, 1]))

    def test_connectivity_detection(self):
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
        for name in ("tiny", "easy", "medium", "hard", "tatham_easy", "tatham_medium"):
            Puzzle.from_file(os.path.join(HERE, "puzzles", f"{name}.txt"))


class BacktrackingTests(unittest.TestCase):
    def test_tiny_and_backtracks_counter(self):
        p = Puzzle.from_text(TINY)
        sol, stats = solve_backtracking(p)
        self.assertEqual(sol, [2, 1])
        self.assertTrue(stats["solved"])
        self.assertEqual(stats["backtracks"], 0)

    def test_unsolvable_cases_record_backtracks(self):
        for text in ("3 . 1\n", CROSS, "1 . 1 . 1\n"):
            sol, stats = solve_backtracking(Puzzle.from_text(text))
            self.assertIsNone(sol, text)
            self.assertFalse(stats["timed_out"])
            self.assertGreaterEqual(stats["backtracks"], 1)

    def test_solves_all_dataset_and_tatham_files(self):
        for name in ("easy", "medium", "hard", "tatham_easy", "tatham_medium"):
            p = Puzzle.from_file(os.path.join(HERE, "puzzles", f"{name}.txt"))
            sol, stats = solve_backtracking(p, timeout=30)
            self.assertTrue(p.is_solved(sol), name)
            self.assertIn("backtracks", stats)

    def test_random_puzzles(self):
        for seed in range(12):
            p, _ = generate_puzzle(9, 9, 16, seed=seed)
            sol, _ = solve_backtracking(p, timeout=30)
            self.assertTrue(p.is_solved(sol), seed)

    def test_basic_ablation_mode_agrees_on_small_puzzle(self):
        p, _ = generate_puzzle(7, 7, 10, seed=3)
        sol, stats = solve_backtracking(p, mode="basic")
        self.assertTrue(p.is_solved(sol))
        self.assertIn("backtracks", stats)

    def test_timeout_is_respected(self):
        p, _ = generate_puzzle(20, 20, 80, seed=1)
        _, stats = solve_backtracking(p, timeout=0.2, mode="basic")
        self.assertLess(stats["time"], 2.0)


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.p, self.known = generate_puzzle(10, 10, 22, seed=1)
        self.rng = random.Random(0)

    def test_fitness_zero_only_for_solutions(self):
        self.assertEqual(fitness(self.p, self.known), 0)
        self.assertGreater(fitness(self.p, self.p.empty_solution()), 0)

    def test_selection_methods(self):
        pop = init_population(self.p, 20, self.rng)
        fits = [fitness(self.p, s) for s in pop]
        self.assertIn(tournament_selection(pop, fits, self.rng, k=3), pop)
        self.assertIn(roulette_selection(pop, fits, self.rng), pop)
        self.assertIn(rank_selection(pop, fits, self.rng), pop)
        for method in ("tournament", "roulette", "rank"):
            self.assertIn(select_parent(pop, fits, self.rng, method=method), pop)

    def test_crossover_kinds(self):
        pop = init_population(self.p, 10, self.rng)
        a, b = pop[0], pop[1]
        for kind in ("uniform", "one_point", "two_point"):
            c1, c2 = crossover(a, b, self.rng, kind)
            self.assertEqual(len(c1), len(a))
            self.assertEqual(len(c2), len(b))
            self.assertTrue(all(g in (0, 1, 2) for g in c1 + c2))

    def test_mutation_kinds(self):
        pop = init_population(self.p, 5, self.rng, guided_ratio=0.0)
        a = pop[0]
        m_reset = mutate(a, 1.0, self.rng, kind="random_reset")
        self.assertTrue(all(x != y for x, y in zip(a, m_reset)))
        m_step = mutate(a, 1.0, self.rng, kind="step")
        self.assertTrue(all(abs(x - y) == 1 for x, y in zip(a, m_step)))
        m_guided = mutate(a, 0.5, self.rng, kind="guided", puzzle=self.p)
        self.assertEqual(len(m_guided), len(a))
        self.assertTrue(all(g in (0, 1, 2) for g in m_guided))
        for kind in ("random_reset", "step", "guided"):
            self.assertEqual(mutate(a, 0.0, self.rng, kind=kind, puzzle=self.p), a)

    def test_survivor_modes_and_zero_elites(self):
        for surv, elites in (
            ("generational", 0),
            ("generational", 2),
            ("mu_plus_lambda", 0),
        ):
            sol, st = run_ga(
                self.p,
                pop_size=24,
                generations=15,
                seed=5,
                survivor_method=surv,
                elite_count=elites,
                guided_ratio=0.0,
            )
            self.assertEqual(len(sol), self.p.n_edges)
            self.assertEqual(len(st["history"]), len(st["avg_history"]))
            for best_v, mean_v in zip(st["history"], st["avg_history"]):
                self.assertGreaterEqual(mean_v, best_v)

    def test_ga_operator_combinations(self):
        for sel in ("tournament", "roulette", "rank"):
            for cx in ("uniform", "one_point", "two_point"):
                for mut in ("random_reset", "step", "guided"):
                    sol, st = run_ga(
                        self.p,
                        pop_size=16,
                        generations=5,
                        seed=3,
                        selection_method=sel,
                        crossover_kind=cx,
                        mutation_kind=mut,
                        guided_ratio=0.0,
                    )
                    self.assertEqual(len(sol), self.p.n_edges)
                    self.assertEqual(len(st["history"]), len(st["avg_history"]))

    def test_local_search_strategies_and_eval_count(self):
        for strategy in ("steepest", "first_improvement"):
            for ind in init_population(self.p, 8, self.rng, guided_ratio=0.0):
                before = fitness(self.p, ind)
                better, after, used = local_search(
                    self.p, ind, self.rng, max_steps=8, strategy=strategy, return_stats=True
                )
                self.assertEqual(after, fitness(self.p, better))
                self.assertLessEqual(after, before)
                self.assertGreater(used, 0)

    def test_ma_evaluations_and_learning_modes(self):
        _, st_no_ls = run_ma(
            self.p,
            pop_size=16,
            generations=6,
            seed=4,
            local_search_rate=0.0,
            guided_ratio=0.0,
        )
        _, st_ls = run_ma(
            self.p,
            pop_size=16,
            generations=6,
            seed=4,
            local_search_rate=1.0,
            local_search_steps=5,
            guided_ratio=0.0,
        )
        self.assertGreater(st_ls["evaluations"], st_no_ls["evaluations"])
        self.assertGreater(st_ls["local_searches"], 0)

        for mode in ("lamarckian", "baldwinian"):
            for strat in ("steepest", "first_improvement"):
                sol, st = run_ma(
                    self.p,
                    pop_size=16,
                    generations=6,
                    seed=9,
                    ls_strategy=strat,
                    learning_mode=mode,
                    guided_ratio=0.2,
                )
                self.assertEqual(len(sol), self.p.n_edges)
                self.assertEqual(len(st["history"]), len(st["avg_history"]))
                if st["solved"]:
                    self.assertTrue(self.p.is_solved(sol))

    def test_reproducible_with_seed(self):
        s1, st1 = run_ga(self.p, pop_size=30, generations=25, seed=7)
        s2, st2 = run_ga(self.p, pop_size=30, generations=25, seed=7)
        self.assertEqual(s1, s2)
        self.assertEqual(st1["history"], st2["history"])
        self.assertEqual(st1["avg_history"], st2["avg_history"])

    def test_history_never_increases(self):
        _, st = run_ga(self.p, pop_size=30, generations=30, seed=2)
        self.assertTrue(all(b <= a for a, b in zip(st["history"], st["history"][1:])))

    def test_ga_and_ma_solve_easy_file(self):
        p = Puzzle.from_file(os.path.join(HERE, "puzzles", "easy.txt"))
        for fn in (run_ga, run_ma):
            sol, stats = fn(p, seed=1, time_limit=20)
            self.assertTrue(stats["solved"])
            self.assertTrue(p.is_solved(sol))

    def test_ma_solves_medium_file(self):
        p = Puzzle.from_file(os.path.join(HERE, "puzzles", "medium.txt"))
        sol, _ = run_ma(p, seed=1000, time_limit=30)
        self.assertTrue(p.is_solved(sol))

    def test_callback_receives_mean_fitness(self):
        calls = []
        run_ga(
            self.p,
            pop_size=10,
            generations=5,
            seed=1,
            callback=lambda s, info: calls.append(info),
        )
        self.assertEqual(calls[0]["generation"], 0)
        self.assertIn("mean_fitness", calls[0])


class UIHelperTests(unittest.TestCase):
    def test_island_state(self):
        p = Puzzle.from_text(TINY)
        self.assertEqual(island_state(p, None, 0), "idle")
        self.assertEqual(island_state(p, [2, 1], 0), "ok")
        self.assertEqual(island_state(p, [1, 1], 0), "short")
        self.assertEqual(island_state(p, [2, 2], 1), "over")

    def test_bridge_lines_single_double_and_crossing(self):
        p = Puzzle.from_text(TINY)
        self.assertEqual(bridge_lines(p, None, 40.0, 12.0), [])
        lines = bridge_lines(p, [2, 1], 40.0, 12.0)
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(not bad for *_, bad in lines))

        pc = Puzzle.from_text(CROSS)
        cross_lines = bridge_lines(pc, [1, 1], 40.0, 12.0)
        self.assertEqual(len(cross_lines), 2)
        self.assertTrue(all(bad for *_, bad in cross_lines))

    def test_cell_at(self):
        self.assertEqual(cell_at(0, 0, 40.0, 5, 5), (0, 0))
        self.assertEqual(cell_at(85, 45, 40.0, 5, 5), (1, 2))
        self.assertIsNone(cell_at(-1, 10, 40.0, 5, 5))
        self.assertIsNone(cell_at(210, 10, 40.0, 5, 5))
        self.assertIsNone(cell_at(10, 10, 0.0, 5, 5))


if __name__ == "__main__":
    unittest.main(verbosity=1)
