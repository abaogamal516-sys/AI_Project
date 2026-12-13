"""Benchmark runner, 6-factor parameter sensitivity study, and chart generator."""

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
PARAM_CSV = os.path.join(ROOT, "docs", "param_study.csv")
HISTORIES = os.path.join(ROOT, "docs", "histories.json")
DIAGRAMS = os.path.join(ROOT, "docs", "diagrams")

LEVELS = {
    "easy": (8, 8, 14, 101),
    "medium": (11, 11, 30, 202),
    "hard": (15, 15, 50, 303),
}
TATHAM_FILES = ("tatham_easy.txt", "tatham_medium.txt")

ALGO_BT = "Backtracking"
ALGO_BT_ABL = "Backtracking (Ablation: P1 & P3 Only)"
ALGO_GA = "GA"
ALGO_MA = "MA"

FIELDS = [
    "level",
    "instance",
    "islands",
    "edges",
    "algorithm",
    "run",
    "solved",
    "time",
    "effort",
    "evaluations",
    "backtracks",
    "best_fitness",
]

PARAM_FIELDS = [
    "factor",
    "setting",
    "algorithm",
    "run",
    "solved",
    "time",
    "generations",
    "evaluations",
    "best_fitness",
    "final_mean_fitness",
]


def load_instance(level: str, index: int) -> Puzzle:
    """Load a benchmark instance from puzzles/ or generate a seeded instance."""
    if level == "tatham":
        return Puzzle.from_file(os.path.join(ROOT, "puzzles", TATHAM_FILES[index]))
    rows, cols, n, seed = LEVELS[level]
    if index == 0:
        return Puzzle.from_file(os.path.join(ROOT, "puzzles", f"{level}.txt"))
    puzzle, _ = generate_puzzle(rows, cols, n, seed=seed + index)
    return puzzle


def run_benchmark(levels, instances, runs, bt_timeout, time_limit, ga_cfg, ma_cfg, append):
    """Execute Backtracking, Backtracking Ablation, GA, and MA across benchmark levels."""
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
            lv_instances = [0, 1] if level == "tatham" else instances
            for idx in lv_instances:
                puzzle = load_instance(level, idx)
                base = {
                    "level": level,
                    "instance": idx,
                    "islands": puzzle.n_islands,
                    "edges": puzzle.n_edges,
                }
                print(f"\n== {level} #{idx}: {puzzle}")

                abl_timeout = min(bt_timeout, 8.0) if level in ("medium", "hard") else bt_timeout
                for name, mode_, lim in (
                    (ALGO_BT, "full", bt_timeout),
                    (ALGO_BT_ABL, "basic", abl_timeout),
                ):
                    sol, st = solve_backtracking(puzzle, timeout=lim, mode=mode_)
                    ok = bool(sol) and puzzle.is_solved(sol)
                    writer.writerow(
                        {
                            **base,
                            "algorithm": name,
                            "run": 0,
                            "solved": int(ok),
                            "time": round(st["time"], 4),
                            "effort": st["nodes"],
                            "evaluations": "",
                            "backtracks": st["backtracks"],
                            "best_fitness": "",
                        }
                    )
                    print(
                        f"   {name:37s} solved={ok} nodes={st['nodes']} "
                        f"backtracks={st['backtracks']} time={st['time']:.3f}s"
                    )

                for name, fn, cfg in ((ALGO_GA, run_ga, ga_cfg), (ALGO_MA, run_ma, ma_cfg)):
                    wins, times = 0, []
                    for r in range(runs):
                        sol, st = fn(puzzle, seed=1000 + r, time_limit=time_limit, **cfg)
                        ok = puzzle.is_solved(sol)
                        wins += int(ok)
                        times.append(st["time"])
                        writer.writerow(
                            {
                                **base,
                                "algorithm": name,
                                "run": r,
                                "solved": int(ok),
                                "time": round(st["time"], 4),
                                "effort": st["generations"],
                                "evaluations": st["evaluations"],
                                "backtracks": "",
                                "best_fitness": st["best_fitness"],
                            }
                        )
                        histories[f"{level}|{idx}|{name}|{r}"] = {
                            "best": st["history"],
                            "mean": st["avg_history"],
                        }
                        f.flush()
                    print(
                        f"   {name:37s} success={wins}/{runs} "
                        f"mean time={statistics.mean(times):.2f}s"
                    )

    with open(HISTORIES, "w", encoding="utf-8") as f:
        json.dump(histories, f)


def run_param_study(runs: int = 8, time_limit: float = 8.0):
    """Run controlled sensitivity experiments across all six mandatory EA/MA factors."""
    os.makedirs(os.path.dirname(PARAM_CSV), exist_ok=True)
    puzzle = Puzzle.from_file(os.path.join(ROOT, "puzzles", "medium.txt"))
    inv_e = 1.0 / puzzle.n_edges

    # Use guided_ratio=0.2 so Generation 0 initialization does not mask operator effects.
    ga_base = dict(
        pop_size=80,
        generations=250,
        crossover_rate=0.8,
        mutation_rate=inv_e,
        selection_method="tournament",
        crossover_kind="uniform",
        mutation_kind="random_reset",
        survivor_method="generational",
        tournament_k=3,
        elite_count=2,
        guided_ratio=0.2,
    )
    ma_base = dict(
        pop_size=40,
        generations=100,
        crossover_rate=0.8,
        mutation_rate=inv_e,
        local_search_rate=0.3,
        local_search_steps=10,
        selection_method="tournament",
        crossover_kind="uniform",
        mutation_kind="random_reset",
        survivor_method="generational",
        ls_strategy="steepest",
        learning_mode="lamarckian",
        tournament_k=3,
        elite_count=2,
        guided_ratio=0.2,
    )

    configs = [
        # Factor 1: Parents' Selection
        ("selection", "Tournament (k=3)", "GA", {**ga_base, "selection_method": "tournament", "tournament_k": 3}),
        ("selection", "Tournament (k=5)", "GA", {**ga_base, "selection_method": "tournament", "tournament_k": 5}),
        ("selection", "Roulette Wheel", "GA", {**ga_base, "selection_method": "roulette"}),
        ("selection", "Linear Rank", "GA", {**ga_base, "selection_method": "rank"}),
        # Factor 2: Crossover Approaches
        ("crossover", "Uniform", "GA", {**ga_base, "crossover_kind": "uniform"}),
        ("crossover", "One-Point", "GA", {**ga_base, "crossover_kind": "one_point"}),
        ("crossover", "Two-Point", "GA", {**ga_base, "crossover_kind": "two_point"}),
        # Factor 3: Mutation Approaches & Rates
        ("mutation_type", "Random Reset (1/E)", "GA", {**ga_base, "mutation_kind": "random_reset", "mutation_rate": inv_e}),
        ("mutation_type", "Step +/-1 (1/E)", "GA", {**ga_base, "mutation_kind": "step", "mutation_rate": inv_e}),
        ("mutation_type", "Guided (1/E)", "GA", {**ga_base, "mutation_kind": "guided", "mutation_rate": inv_e}),
        ("mutation_rate", "Rate 0.5/E (0.012)", "GA", {**ga_base, "mutation_rate": 0.5 * inv_e}),
        ("mutation_rate", "Rate 1/E (0.024)", "GA", {**ga_base, "mutation_rate": 1.0 * inv_e}),
        ("mutation_rate", "Rate 2/E (0.049)", "GA", {**ga_base, "mutation_rate": 2.0 * inv_e}),
        ("mutation_rate", "Rate 4/E (0.098)", "GA", {**ga_base, "mutation_rate": 4.0 * inv_e}),
        # Factor 4: Population Size
        ("pop_size", "Pop 20", "GA", {**ga_base, "pop_size": 20}),
        ("pop_size", "Pop 50", "GA", {**ga_base, "pop_size": 50}),
        ("pop_size", "Pop 100", "GA", {**ga_base, "pop_size": 100}),
        ("pop_size", "Pop 200", "GA", {**ga_base, "pop_size": 200}),
        # Factor 5: Local Search Design & Parameters
        ("ls_design", "Steepest / Lamarckian", "MA", {**ma_base, "ls_strategy": "steepest", "learning_mode": "lamarckian"}),
        ("ls_design", "First-Imp / Lamarckian", "MA", {**ma_base, "ls_strategy": "first_improvement", "learning_mode": "lamarckian"}),
        ("ls_design", "Steepest / Baldwinian", "MA", {**ma_base, "ls_strategy": "steepest", "learning_mode": "baldwinian"}),
        ("ls_design", "First-Imp / Baldwinian", "MA", {**ma_base, "ls_strategy": "first_improvement", "learning_mode": "baldwinian"}),
        ("ls_rate", "LS Rate 0.1", "MA", {**ma_base, "local_search_rate": 0.1}),
        ("ls_rate", "LS Rate 0.3", "MA", {**ma_base, "local_search_rate": 0.3}),
        ("ls_rate", "LS Rate 0.6", "MA", {**ma_base, "local_search_rate": 0.6}),
        ("ls_steps", "LS Steps 5", "MA", {**ma_base, "local_search_steps": 5}),
        ("ls_steps", "LS Steps 10", "MA", {**ma_base, "local_search_steps": 10}),
        ("ls_steps", "LS Steps 20", "MA", {**ma_base, "local_search_steps": 20}),
        # Factor 6: Survivors' Selection & Elitism
        ("survivors", "Generational (Elite 0)", "GA", {**ga_base, "survivor_method": "generational", "elite_count": 0}),
        ("survivors", "Generational (Elite 2)", "GA", {**ga_base, "survivor_method": "generational", "elite_count": 2}),
        ("survivors", "Generational (Elite 5)", "GA", {**ga_base, "survivor_method": "generational", "elite_count": 5}),
        ("survivors", "(mu+lambda) Truncation", "GA", {**ga_base, "survivor_method": "mu_plus_lambda", "elite_count": 0}),
        # Initialization comparison (inside GA)
        ("init_ratio", "Guided Init 0%", "GA", {**ga_base, "guided_ratio": 0.0}),
        ("init_ratio", "Guided Init 20%", "GA", {**ga_base, "guided_ratio": 0.2}),
        ("init_ratio", "Guided Init 50%", "GA", {**ga_base, "guided_ratio": 0.5}),
    ]

    print(f"Running 6-factor parameter study on puzzles/medium.txt ({runs} runs/setting)...")
    with open(PARAM_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PARAM_FIELDS)
        writer.writeheader()
        for factor, setting, algo, cfg in configs:
            fn = run_ga if algo == "GA" else run_ma
            fits, wins, times = [], 0, []
            for r in range(runs):
                sol, st = fn(puzzle, seed=2000 + r, time_limit=time_limit, **cfg)
                ok = puzzle.is_solved(sol)
                wins += int(ok)
                fits.append(st["best_fitness"])
                times.append(st["time"])
                writer.writerow(
                    {
                        "factor": factor,
                        "setting": setting,
                        "algorithm": algo,
                        "run": r,
                        "solved": int(ok),
                        "time": round(st["time"], 4),
                        "generations": st["generations"],
                        "evaluations": st["evaluations"],
                        "best_fitness": st["best_fitness"],
                        "final_mean_fitness": st["avg_history"][-1] if st["avg_history"] else "",
                    }
                )
            f.flush()
            print(
                f"  [{factor:13s}] {setting:24s} ({algo})  "
                f"solved={wins}/{runs}  mean_fit={statistics.mean(fits):.2f}  "
                f"time={statistics.mean(times):.2f}s"
            )
    print("Parameter study saved to", PARAM_CSV)


def read_csv(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarise(rows):
    """Aggregate benchmark metrics by (level, algorithm)."""
    out = []
    all_levels = list(LEVELS) + ["tatham"]
    for level in all_levels:
        for algo in (ALGO_BT, ALGO_BT_ABL, ALGO_GA, ALGO_MA):
            sel = [r for r in rows if r["level"] == level and r["algorithm"] == algo]
            if not sel:
                continue
            solved = [r for r in sel if r["solved"] == "1"]
            fits = [float(r["best_fitness"]) for r in sel if r["best_fitness"] != ""]
            out.append(
                {
                    "level": level,
                    "algorithm": algo,
                    "runs": len(sel),
                    "success_rate": 100.0 * len(solved) / len(sel),
                    "mean_time": statistics.mean(float(r["time"]) for r in sel),
                    "mean_time_solved": (
                        statistics.mean(float(r["time"]) for r in solved)
                        if solved
                        else float("nan")
                    ),
                    "mean_effort_solved": (
                        statistics.mean(float(r["effort"]) for r in solved)
                        if solved
                        else float("nan")
                    ),
                    "mean_best_fitness": statistics.mean(fits) if fits else float("nan"),
                }
            )
    return out


def print_summary():
    rows = read_csv(RESULTS_CSV)
    print(
        f"{'level':8s}{'algorithm':39s}{'runs':>5s}{'success %':>11s}"
        f"{'mean time':>11s}{'time(sol)':>11s}{'effort(sol)':>13s}"
    )
    for s in summarise(rows):
        print(
            f"{s['level']:8s}{s['algorithm']:39s}{s['runs']:5d}{s['success_rate']:11.1f}"
            f"{s['mean_time']:11.3f}{s['mean_time_solved']:11.3f}{s['mean_effort_solved']:13.1f}"
        )


def _mean_padded(curves: list[list[float]]) -> list[float]:
    length = max(len(c) for c in curves)
    padded = [c + [c[-1]] * (length - len(c)) for c in curves]
    return [statistics.mean(c[g] for c in padded) for g in range(length)]


def make_plots():
    """Generate all 300-DPI benchmark and parameter-sensitivity charts in docs/diagrams/."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cccccc",
            "grid.alpha": 0.3,
        }
    )

    os.makedirs(DIAGRAMS, exist_ok=True)
    rows = read_csv(RESULTS_CSV)
    summary = summarise(rows)
    levels = [lv for lv in ("easy", "medium", "hard", "tatham") if any(s["level"] == lv for s in summary)]
    level_labels = {"easy": "Easy\n(8x8)", "medium": "Medium\n(11x11)", "hard": "Hard\n(15x15)", "tatham": "Simon Tatham\n(7x7 & 10x10)"}

    algos = [ALGO_BT, ALGO_BT_ABL, ALGO_GA, ALGO_MA]
    short_labels = {
        ALGO_BT: "Backtracking (Full)",
        ALGO_BT_ABL: "Backtracking (Ablation: P1 & P3)",
        ALGO_GA: "Genetic Algorithm (GA)",
        ALGO_MA: "Memetic Algorithm (MA)",
    }
    colors = {
        ALGO_BT: "#1B365D",
        ALGO_BT_ABL: "#8DA0CB",
        ALGO_GA: "#DD8452",
        ALGO_MA: "#2E8B57",
    }

    # 1. Success rate bar chart
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    width = 0.2
    for k, algo in enumerate(algos):
        vals = [
            next((s["success_rate"] for s in summary if s["level"] == lv and s["algorithm"] == algo), 0.0)
            for lv in levels
        ]
        xs = [i + (k - 1.5) * width for i in range(len(levels))]
        bars_obj = ax.bar(xs, vals, width, label=short_labels[algo], color=colors[algo])
        for b, v in zip(bars_obj, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([level_labels[lv] for lv in levels])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Solver Success Rate Across Difficulty Levels")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(DIAGRAMS, "success_rate_comparison.png"), dpi=300)
    plt.close(fig)

    # 2. Execution time bar chart (log scale)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for k, algo in enumerate(algos):
        vals = [
            max(0.0005, next((s["mean_time"] for s in summary if s["level"] == lv and s["algorithm"] == algo), 0.0005))
            for lv in levels
        ]
        xs = [i + (k - 1.5) * width for i in range(len(levels))]
        ax.bar(xs, vals, width, label=short_labels[algo], color=colors[algo])
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([level_labels[lv] for lv in levels])
    ax.set_yscale("log")
    ax.set_ylabel("Mean Execution Time per Run (s, log scale)")
    ax.set_title("Mean Execution Time Across Difficulty Levels")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(DIAGRAMS, "execution_time_comparison.png"), dpi=300)
    plt.close(fig)

    # 3 & 4. Separate GA and MA convergence plots (Best + Mean population fitness)
    if os.path.exists(HISTORIES):
        with open(HISTORIES, encoding="utf-8") as f:
            hist = json.load(f)
        conv_levels = [lv for lv in ("easy", "medium", "hard") if any(k.startswith(f"{lv}|") for k in hist)]

        def plot_separate(algo_name: str, color_best: str, color_mean: str, title: str, filename: str):
            fig, axes = plt.subplots(1, len(conv_levels), figsize=(4.5 * len(conv_levels), 3.8), squeeze=False)
            for ax, lv in zip(axes[0], conv_levels):
                best_curves = [v["best"] for k, v in hist.items() if k.split("|")[0] == lv and k.split("|")[2] == algo_name]
                mean_curves = [v["mean"] for k, v in hist.items() if k.split("|")[0] == lv and k.split("|")[2] == algo_name]
                if not best_curves:
                    continue
                ax.plot(_mean_padded(mean_curves), label="Population Mean Fitness", color=color_mean, linestyle="--", linewidth=1.8)
                ax.plot(_mean_padded(best_curves), label="Best Fitness", color=color_best, linewidth=2.2)
                ax.set_title(level_labels[lv].replace("\n", " "))
                ax.set_xlabel("Generation")
                ax.set_ylabel("Penalty Fitness (Lower is Better)")
                ax.grid(True)
                ax.legend(fontsize=8)
            fig.suptitle(title, fontweight="bold")
            fig.tight_layout()
            fig.savefig(os.path.join(DIAGRAMS, filename), dpi=300)
            plt.close(fig)

        plot_separate(
            ALGO_GA,
            "#D95F02",
            "#7570B3",
            "Genetic Algorithm (GA) Convergence: Best vs. Population Mean Fitness",
            "ga_convergence_separate.png",
        )
        plot_separate(
            ALGO_MA,
            "#1B9E77",
            "#386CB0",
            "Memetic Algorithm (MA) Convergence: Best vs. Population Mean Fitness",
            "ma_convergence_separate.png",
        )

        # 5. Direct GA vs. MA comparison on Medium & Hard
        comp_levels = [lv for lv in ("medium", "hard") if lv in conv_levels]
        if comp_levels:
            fig, axes = plt.subplots(1, len(comp_levels), figsize=(5.2 * len(comp_levels), 4.0), squeeze=False)
            for ax, lv in zip(axes[0], comp_levels):
                for algo_name, col in ((ALGO_GA, colors[ALGO_GA]), (ALGO_MA, colors[ALGO_MA])):
                    curves = [v["best"] for k, v in hist.items() if k.split("|")[0] == lv and k.split("|")[2] == algo_name]
                    if curves:
                        ax.plot(_mean_padded(curves), label=short_labels[algo_name], color=col, linewidth=2.2)
                ax.set_title(level_labels[lv].replace("\n", " "))
                ax.set_xlabel("Generation")
                ax.set_ylabel("Mean Best Penalty Fitness")
                ax.grid(True)
                ax.legend(fontsize=8.5)
            fig.suptitle("GA vs. MA Convergence Comparison (Medium & Hard)", fontweight="bold")
            fig.tight_layout()
            fig.savefig(os.path.join(DIAGRAMS, "ga_vs_ma_convergence.png"), dpi=300)
            plt.close(fig)

    # 6 & 7. Parameter Sensitivity Charts (6 mandatory factors)
    if os.path.exists(PARAM_CSV):
        prows = read_csv(PARAM_CSV)

        def agg_factor(factor_name: str):
            settings = []
            for r in prows:
                if r["factor"] == factor_name and r["setting"] not in settings:
                    settings.append(r["setting"])
            means, succs, times = [], [], []
            for s in settings:
                sub = [r for r in prows if r["factor"] == factor_name and r["setting"] == s]
                means.append(statistics.mean(float(r["best_fitness"]) for r in sub))
                succs.append(100.0 * sum(int(r["solved"]) for r in sub) / len(sub))
                times.append(statistics.mean(float(r["time"]) for r in sub))
            return settings, means, succs, times

        # Figure 1: Operators (Selection, Crossover, Mutation Type & Rate)
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
        panels_1 = [
            (axes[0, 0], "selection", "Factor 1: Parents' Selection (GA)", "#1B365D"),
            (axes[0, 1], "crossover", "Factor 2: Crossover Approach (GA)", "#2E8B57"),
            (axes[1, 0], "mutation_type", "Factor 3a: Mutation Approach (GA)", "#DD8452"),
            (axes[1, 1], "mutation_rate", "Factor 3b: Mutation Rate (GA)", "#8C564B"),
        ]
        for ax, fac, title, col in panels_1:
            labels, means, succs, _ = agg_factor(fac)
            xs = range(len(labels))
            bars_obj = ax.bar(xs, means, color=col, alpha=0.88, width=0.55)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
            ax.set_ylabel("Mean Final Penalty (Lower is Better)")
            ax.set_title(title)
            ax.grid(axis="y")
            top = max(means) if means else 1.0
            ax.set_ylim(0, max(top * 1.28, 1.0))
            for b, m, sr in zip(bars_obj, means, succs):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    m + top * 0.03 + 0.05,
                    f"{m:.2f}\n({sr:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        fig.suptitle("Parameter Sensitivity Part 1: Evolutionary Operators (Medium Puzzle)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(DIAGRAMS, "param_sensitivity_1_operators.png"), dpi=300)
        plt.close(fig)

        # Figure 2: Tuning (Population Size, LS Design, LS Rate/Steps, Survivors & Elitism)
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
        panels_2 = [
            (axes[0, 0], "pop_size", "Factor 4: Population Size (GA)", "#4C72B0"),
            (axes[0, 1], "ls_design", "Factor 5a: Local Search Strategy & Mode (MA)", "#1B9E77"),
            (axes[1, 0], "ls_rate", "Factor 5b: Local Search Rate & Steps (MA)", "#7570B3"),
            (axes[1, 1], "survivors", "Factor 6: Survivors' Selection & Elitism (GA)", "#C44E52"),
        ]
        for ax, fac, title, col in panels_2:
            if fac == "ls_rate":
                l1, m1, s1, _ = agg_factor("ls_rate")
                l2, m2, s2, _ = agg_factor("ls_steps")
                labels, means, succs = l1 + l2, m1 + m2, s1 + s2
            else:
                labels, means, succs, _ = agg_factor(fac)
            xs = range(len(labels))
            bars_obj = ax.bar(xs, means, color=col, alpha=0.88, width=0.55)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.2)
            ax.set_ylabel("Mean Final Penalty (Lower is Better)")
            ax.set_title(title)
            ax.grid(axis="y")
            top = max(means) if means else 1.0
            ax.set_ylim(0, max(top * 1.32, 1.0))
            for b, m, sr in zip(bars_obj, means, succs):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    m + top * 0.03 + 0.05,
                    f"{m:.2f}\n({sr:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )
        fig.suptitle("Parameter Sensitivity Part 2: Population, Local Search & Survival (Medium Puzzle)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(DIAGRAMS, "param_sensitivity_2_tuning.png"), dpi=300)
        plt.close(fig)

    print("Charts saved in", DIAGRAMS)


def main():
    ap = argparse.ArgumentParser(description="Hashiwokakero benchmark and parameter study runner")
    ap.add_argument("--levels", nargs="+", default=["easy", "medium", "hard", "tatham"],
                    choices=["easy", "medium", "hard", "tatham"])
    ap.add_argument("--instances", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--runs", type=int, default=10, help="runs per instance for GA and MA")
    ap.add_argument("--bt-timeout", type=float, default=15.0)
    ap.add_argument("--time-limit", type=float, default=12.0, help="seconds per GA/MA run")
    ap.add_argument("--ga-pop", type=int, default=100)
    ap.add_argument("--ga-gens", type=int, default=500)
    ap.add_argument("--ma-pop", type=int, default=50)
    ap.add_argument("--ma-gens", type=int, default=200)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--param-study", action="store_true", help="run 6-factor parameter sensitivity study")
    ap.add_argument("--param-runs", type=int, default=8)
    ap.add_argument("--plot", action="store_true", help="build all charts from saved CSV/JSON")
    args = ap.parse_args()

    if args.param_study:
        start = time.perf_counter()
        run_param_study(runs=args.param_runs)
        print(f"Parameter study completed in {time.perf_counter() - start:.1f}s")
        if args.plot:
            make_plots()
        return

    if args.plot:
        print_summary()
        make_plots()
        return

    start = time.perf_counter()
    run_benchmark(
        args.levels,
        args.instances,
        args.runs,
        args.bt_timeout,
        args.time_limit,
        {"pop_size": args.ga_pop, "generations": args.ga_gens},
        {"pop_size": args.ma_pop, "generations": args.ma_gens},
        args.append,
    )
    print(f"\nDone in {time.perf_counter() - start:.1f}s -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()
