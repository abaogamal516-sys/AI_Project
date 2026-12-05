"""
experiments.py
==============
Runs Backtracking, GA and MA on the benchmark puzzles and stores the results.

Usage examples
--------------
    python experiments.py --levels easy medium --runs 10
    python experiments.py --levels hard --instances 0 1 --runs 10 --append
    python experiments.py --plot            # build the charts from the saved results

Instances
---------
For every difficulty level, instance 0 is the file in puzzles/ ("easy.txt" ...).
Instances 1, 2, ... are extra puzzles of the same size produced by the generator
with fixed seeds, so every run of this script uses exactly the same puzzles.

Outputs
-------
    docs/results.csv         one row per (puzzle, algorithm, run)
    docs/histories.json      best-fitness-per-generation curves of the GA / MA runs
    docs/diagrams/*.png      charts (with --plot)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time

from src.backtracking import solve_backtracking
from src.genetic import run_ga
from src.memetic import run_ma
from src.puzzle import Puzzle, generate_puzzle

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(ROOT, "docs", "results.csv")
HISTORIES = os.path.join(ROOT, "docs", "histories.json")
DIAGRAMS = os.path.join(ROOT, "docs", "diagrams")

# rows, cols, islands, base seed (the same values that produced puzzles/*.txt)
LEVELS = {
    "easy": (8, 8, 14, 101),
    "medium": (11, 11, 30, 202),
    "hard": (15, 15, 50, 303),
}
FIELDS = ["level", "instance", "islands", "edges", "algorithm", "run", "solved",
          "time", "effort", "best_fitness"]


def load_instance(level: str, index: int) -> Puzzle:
    rows, cols, n, seed = LEVELS[level]
    if index == 0:
        return Puzzle.from_file(os.path.join(ROOT, "puzzles", f"{level}.txt"))
    puzzle, _ = generate_puzzle(rows, cols, n, seed=seed + index)
    return puzzle


def run_all(levels, instances, runs, bt_timeout, time_limit, ga_cfg, ma_cfg, append):
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    histories = {}
    if append and os.path.exists(HISTORIES):
        with open(HISTORIES, encoding="utf-8") as f:
            histories = json.load(f)

    mode = "a" if append and os.path.exists(RESULTS_CSV) else "w"
    with open(RESULTS_CSV, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if mode == "w":
            writer.writeheader()

        for level in levels:
            for idx in instances:
                puzzle = load_instance(level, idx)
                base = {"level": level, "instance": idx,
                        "islands": puzzle.n_islands, "edges": puzzle.n_edges}
                print(f"\n== {level} #{idx}: {puzzle}")

                # Backtracking is deterministic -> a single run.
                for name, mode_ in (("backtracking", "full"), ("backtracking-basic", "basic")):
                    sol, st = solve_backtracking(puzzle, timeout=bt_timeout, mode=mode_)
                    ok = bool(sol) and puzzle.is_solved(sol)
                    writer.writerow({**base, "algorithm": name, "run": 0, "solved": int(ok),
                                     "time": round(st["time"], 4), "effort": st["nodes"],
                                     "best_fitness": ""})
                    print(f"   {name:19s} solved={ok} nodes={st['nodes']} time={st['time']:.3f}s")

                for name, fn, cfg in (("GA", run_ga, ga_cfg), ("MA", run_ma, ma_cfg)):
                    wins, times = 0, []
                    for r in range(runs):
                        sol, st = fn(puzzle, seed=1000 + r, time_limit=time_limit, **cfg)
                        ok = puzzle.is_solved(sol)
                        wins += ok
                        times.append(st["time"])
                        writer.writerow({**base, "algorithm": name, "run": r, "solved": int(ok),
                                         "time": round(st["time"], 4), "effort": st["generations"],
                                         "best_fitness": st["best_fitness"]})
                        histories[f"{level}|{idx}|{name}|{r}"] = st["history"]
                        f.flush()
                    print(f"   {name:19s} success={wins}/{runs} mean time={statistics.mean(times):.2f}s")

    with open(HISTORIES, "w", encoding="utf-8") as f:
        json.dump(histories, f)


# ---------------------------------------------------------------------- #
# Reporting
# ---------------------------------------------------------------------- #
def read_results():
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarise(rows):
    """Aggregate per (level, algorithm). Returns a list of dicts."""
    out = []
    for level in LEVELS:
        for algo in ("backtracking", "backtracking-basic", "GA", "MA"):
            sel = [r for r in rows if r["level"] == level and r["algorithm"] == algo]
            if not sel:
                continue
            solved = [r for r in sel if r["solved"] == "1"]
            out.append({
                "level": level, "algorithm": algo, "runs": len(sel),
                "success_rate": 100 * len(solved) / len(sel),
                "mean_time": statistics.mean(float(r["time"]) for r in sel),
                "mean_time_solved": (statistics.mean(float(r["time"]) for r in solved)
                                     if solved else float("nan")),
                "mean_effort_solved": (statistics.mean(float(r["effort"]) for r in solved)
                                       if solved else float("nan")),
            })
    return out


def print_summary():
    rows = read_results()
    print(f"{'level':8s}{'algorithm':20s}{'runs':>5s}{'success %':>11s}"
          f"{'mean time':>11s}{'time(solved)':>14s}{'effort(solved)':>16s}")
    for s in summarise(rows):
        print(f"{s['level']:8s}{s['algorithm']:20s}{s['runs']:5d}{s['success_rate']:11.1f}"
              f"{s['mean_time']:11.3f}{s['mean_time_solved']:14.3f}{s['mean_effort_solved']:16.1f}")


def make_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(DIAGRAMS, exist_ok=True)
    rows = read_results()
    summary = summarise(rows)
    levels = [lv for lv in LEVELS if any(s["level"] == lv for s in summary)]
    algos = ["backtracking", "GA", "MA"]
    colors = {"backtracking": "#4C72B0", "GA": "#DD8452", "MA": "#55A868"}
    width = 0.26

    def bars(metric, ylabel, title, filename, log=False):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for k, algo in enumerate(algos):
            vals = []
            for lv in levels:
                s = next((x for x in summary if x["level"] == lv and x["algorithm"] == algo), None)
                vals.append(s[metric] if s else 0)
            ax.bar([i + (k - 1) * width for i in range(len(levels))], vals, width,
                   label=algo, color=colors[algo])
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(DIAGRAMS, filename), dpi=150)
        plt.close(fig)

    bars("success_rate", "Success rate (%)", "Success rate per difficulty", "success_rate.png")
    bars("mean_time", "Mean time per run (s, log scale)", "Mean running time per difficulty",
         "mean_time.png", log=True)

    # Convergence curves: mean best fitness per generation, per level.
    if os.path.exists(HISTORIES):
        with open(HISTORIES, encoding="utf-8") as f:
            hist = json.load(f)
        fig, axes = plt.subplots(1, len(levels), figsize=(4.6 * len(levels), 3.8), squeeze=False)
        for ax, lv in zip(axes[0], levels):
            for algo in ("GA", "MA"):
                curves = [h for key, h in hist.items()
                          if key.split("|")[0] == lv and key.split("|")[2] == algo]
                if not curves:
                    continue
                length = max(len(c) for c in curves)
                padded = [c + [c[-1]] * (length - len(c)) for c in curves]
                mean = [statistics.mean(c[g] for c in padded) for g in range(length)]
                ax.plot(mean, label=algo, color=colors[algo])
            ax.set_title(f"{lv}")
            ax.set_xlabel("generation")
            ax.set_ylabel("mean best fitness (penalty)")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle("Convergence of GA and MA (finished runs keep their final value)")
        fig.tight_layout()
        fig.savefig(os.path.join(DIAGRAMS, "convergence.png"), dpi=150)
        plt.close(fig)
    print("Charts saved in", DIAGRAMS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    ap.add_argument("--instances", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--runs", type=int, default=10, help="runs per instance for GA and MA")
    ap.add_argument("--bt-timeout", type=float, default=20)
    ap.add_argument("--time-limit", type=float, default=20, help="seconds per GA/MA run")
    ap.add_argument("--ga-pop", type=int, default=100)
    ap.add_argument("--ga-gens", type=int, default=500)
    ap.add_argument("--ma-pop", type=int, default=50)
    ap.add_argument("--ma-gens", type=int, default=200)
    ap.add_argument("--append", action="store_true", help="add to the existing results file")
    ap.add_argument("--plot", action="store_true", help="only build charts + summary from saved results")
    args = ap.parse_args()

    if args.plot:
        print_summary()
        make_plots()
        return

    start = time.perf_counter()
    run_all(args.levels, args.instances, args.runs, args.bt_timeout, args.time_limit,
            {"pop_size": args.ga_pop, "generations": args.ga_gens},
            {"pop_size": args.ma_pop, "generations": args.ma_gens}, args.append)
    print(f"\nDone in {time.perf_counter() - start:.1f}s -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()
