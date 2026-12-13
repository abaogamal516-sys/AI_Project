# Hashiwokakero (Bridges) Puzzle Solver

**Course:** Artificial Intelligence (AI310 / CS361) - Fall 2026  
**Institution:** Capital University - Faculty of Computing & Artificial Intelligence  
**Project #10:** Hashiwokakero (Bridges) Puzzle Solver using Backtracking Search, Genetic Algorithm (GA), and Memetic Algorithm (MA).

## Problem Overview

Hashiwokakero (also known as *Bridges* or *Hashi*) is an NP-complete grid logic puzzle. Each numbered cell represents an island (value 1-8) that must be linked to orthogonally neighboring islands with bridges subject to four constraints:

1. Every island must have a total bridge count equal to its required number.
2. At most two parallel bridges may connect any pair of neighboring islands.
3. Bridges run horizontally or vertically only and may never cross another bridge or island.
4. All islands must form a single connected component.

## Team Members & Roles

| Full Name | University ID | Level | Dept | Assigned Role & Deliverables |
|---|---|---|---|---|
| Amr Akram Abdelaziz Abdelkhalek | 212400664 | Level 3 | AI | Genetic Algorithm & Evolutionary Operators (`src/genetic.py`, GA Flowchart, GA Literature) |
| Mohamed Saber Nouh Mohamed | 212401279 | Level 3 | AI | Problem Formulation, Core Engine & Dataset (`src/puzzle.py`, `puzzles/`, `main.py`, Block & Class Diagrams) |
| Youssef Mahmoud Abdelkader Mohamed | 212400880 | Level 3 | AI | Backtracking Solver & Pruning Engine (`src/backtracking.py`, BT/Puzzle Unit Tests, BT Flowchart) |
| Essa Mohamed Mostafa Saeed | 212401203 | Level 3 | AI | Memetic Algorithm & Local Search Design (`src/memetic.py`, MA/GA Unit Tests, MA Flowchart) |
| Abdelrahman Gamal Mohamed Khalifa | 212400566 | Level 3 | AI | Team Coordination, Benchmarks, Parameter Sensitivity & Analysis (`experiments.py`, CSVs, Plots, Analysis) |
| Abdelmalek Mohamed Sayed Mohamed | 212050414 | Level 3 | AI | Graphical User Interface, Live Visualization & Report Compilation (`src/ui.py`, UI Tests, Use-Case Diagram, Screenshots, Final Report) |

## Quick Start

```bash
pip install -r requirements.txt
python main.py                                          # Launch Tkinter GUI
python main.py --solve puzzles/medium.txt --algo bt     # Terminal: Backtracking
python main.py --solve puzzles/medium.txt --algo ga --seed 1   # Terminal: GA
python main.py --solve puzzles/medium.txt --algo ma --seed 1   # Terminal: MA
python tests.py                                         # Run full unit test suite
python experiments.py                                   # Run full comparison benchmark
python experiments.py --param-study                     # Run 6-factor parameter sensitivity suite
python experiments.py --plot                            # Rebuild all charts from saved CSV/JSON
```

Requires Python 3.10 or newer with Tkinter.

## Repository Structure

```text
main.py               CLI and GUI entry point
experiments.py        Benchmark runner, 6-factor sensitivity study, and 300-DPI plot generator
tests.py              Unit test suite for puzzle model, BT, GA, MA, and UI helpers
requirements.txt      Optional Python dependencies for plots and report generation
src/
  puzzle.py           Island & Puzzle classes, text parser, constraint checks, puzzle generator
  backtracking.py     Exact DFS backtracking solver with P1-P4 pruning and ablation mode
  genetic.py          Genetic Algorithm with configurable selection, crossover, mutation, survival
  memetic.py          Memetic Algorithm adding steepest/first-improvement Lamarckian/Baldwinian LS
  ui.py               Tkinter GUI with mouse/keyboard editing, operator controls, live visualization
puzzles/              Built-in puzzles (tiny, easy, medium, hard) and Simon Tatham benchmarks
docs/
  Project_Report.docx Final academic project report
  results.csv         Measured main benchmark data
  param_study.csv     Measured 6-factor parameter sensitivity data
  histories.json      Recorded best and population-mean convergence curves
  diagrams/           Architecture, UML, flowcharts, and benchmark plots
  screenshots/        Real Tkinter GUI screenshots
```

## Solution Representation

All three algorithms operate on the same discrete representation: an integer vector $s \in \{0, 1, 2\}^{|E|}$ with one entry per candidate bridge edge in `puzzle.edges`. `Puzzle.is_solved(sol)` serves as the single verification check across the entire project.
