"""Entry point for the Hashiwokakero (Bridges) solver (GUI and CLI modes)."""

import argparse
import sys

from src.backtracking import solve_backtracking
from src.genetic import run_ga
from src.memetic import run_ma
from src.puzzle import Puzzle


def solve_in_terminal(path: str, algo: str, seed, limit: float) -> int:
    """Load a puzzle file, solve it with the chosen algorithm, and print the result."""
    puzzle = Puzzle.from_file(path)
    print(f"{path}: {puzzle}")
    if algo == "bt":
        sol, stats = solve_backtracking(puzzle, timeout=limit)
        effort = f"nodes: {stats['nodes']}, backtracks: {stats['backtracks']}"
    elif algo == "ga":
        sol, stats = run_ga(puzzle, seed=seed, time_limit=limit)
        effort = (
            f"generations: {stats['generations']}, "
            f"evaluations: {stats['evaluations']}, "
            f"best fitness: {stats['best_fitness']}"
        )
    else:
        sol, stats = run_ma(puzzle, seed=seed, time_limit=limit)
        effort = (
            f"generations: {stats['generations']}, "
            f"evaluations: {stats['evaluations']}, "
            f"best fitness: {stats['best_fitness']}"
        )

    if sol is not None:
        print()
        print(puzzle.render(sol))
        print("\nLegend: '-' single, '=' double (horizontal); '|' single, ':' double (vertical)")
    solved = sol is not None and puzzle.is_solved(sol)
    print(f"\nSolved: {solved}   time: {stats['time']:.3f}s   {effort}")
    return 0 if solved else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Hashiwokakero (Bridges) solver")
    ap.add_argument("--solve", metavar="FILE", help="solve this puzzle file without the GUI")
    ap.add_argument("--algo", choices=("bt", "ga", "ma"), default="bt")
    ap.add_argument("--seed", type=int, default=None, help="random seed for GA / MA")
    ap.add_argument("--time-limit", type=float, default=30, help="seconds")
    args = ap.parse_args()

    if args.solve:
        return solve_in_terminal(args.solve, args.algo, args.seed, args.time_limit)

    try:
        from src.ui import run_app
    except ImportError as exc:
        print("The graphical interface requires tkinter:", exc)
        print("Use terminal mode instead: python main.py --solve puzzles/easy.txt --algo ma")
        return 1
    run_app()
    return 0


if __name__ == "__main__":
    sys.exit(main())
