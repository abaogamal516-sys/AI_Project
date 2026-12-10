# Hashiwokakero (Bridges) Puzzle Solver

AI310 / CS361 Artificial Intelligence, Fall 2026, Capital University - Faculty of Computing & Artificial Intelligence
Project 10: Hashiwokakero solved with **Backtracking Search**, a **Genetic Algorithm (GA)** and a **Memetic Algorithm (MA)**.

## The puzzle

Islands (numbered circles) must be joined by horizontal / vertical bridges so that

1. every island has exactly as many bridges as its number,
2. at most two bridges join any pair of islands,
3. bridges never cross each other or pass over an island,
4. all islands form one connected network.

## Team

| Member | Role | Files |
|---|---|---|
| _Boda_ | Team leader, integration, report | `main.py`, `README.md`, `docs/` |
| _mohamed_ | Puzzle model and constraint checks, dataset | `src/puzzle.py`, `puzzles/` |
| _youssef_ | Backtracking solver | `src/backtracking.py` |
| _Amr_ | Genetic Algorithm | `src/genetic.py` |
| _Essa_ | Memetic Algorithm, experiments | `src/memetic.py`, `experiments.py` |
| _abdo_ | Graphical interface | `src/ui.py` |

## How to run

```
pip install -r requirements.txt     # only matplotlib, used for the charts
python main.py                      # graphical interface
python main.py --solve puzzles/medium.txt --algo ma --seed 1     # terminal mode (bt | ga | ma)
python tests.py                     # automatic tests
python experiments.py --plot        # rebuild the charts from docs/results.csv
```

Python 3.10 or newer is required (Tkinter is used for the interface).

## Project structure

```
main.py             entry point (GUI, or --solve for the terminal)
experiments.py      benchmark of the three algorithms -> docs/results.csv, docs/diagrams/
tests.py            unit tests
src/puzzle.py       Island / Puzzle classes, file parsing, all constraint checks, puzzle generator
src/backtracking.py exact search with pruning
src/genetic.py      GA: fitness, selection, crossover, mutation
src/memetic.py      MA: GA + local search
src/ui.py           Tkinter interface
puzzles/            tiny, easy, medium, hard puzzle files
docs/               report draft, results, charts, member task descriptions
```

## Puzzle file format

One grid row per line, cells separated by spaces. A digit `1`-`8` is an island and `.` is an empty cell.
Lines starting with `#` are comments.

```
2 . . 3
. . . .
. . . 1
```

## Common solution encoding

Every algorithm works on the same representation: a list with one value (0, 1 or 2) per *candidate bridge*
(`puzzle.edges`, i.e. pairs of neighbouring islands) giving how many bridges are built there.
`puzzle.is_solved(solution)` is the single source of truth for correctness.

## Algorithms in short

* **Backtracking** - assigns 0/1/2 bridges edge by edge (most constrained islands first) and backs up as soon as an island
  has too many bridges, can no longer reach its number, a crossing is created, or the islands can no longer be connected.
* **GA** - chromosome = bridge list; fitness = capacity errors + 3 x crossings + 4 x (components - 1) (penalty, 0 = solved);
  tournament selection, uniform crossover, per-gene mutation, elitism, half of the initial population built greedily.
* **MA** - the same GA, but each offspring may first run a steepest-descent local search (single-bridge changes, then pairs
  of neighbouring bridges when stuck) and keeps the improved chromosome.

## Results (see `docs/results.csv`, `docs/REPORT_DRAFT.md`)

3 puzzles per difficulty, 10 runs per instance for GA / MA (time limit 15 s per run).

| Level | Backtracking | GA success | MA success |
|---|---|---|---|
| easy (8x8, 14 islands) | 3/3 solved, < 0.01 s | 100 % | 100 % |
| medium (11x11, 30 islands) | 3/3 solved, < 0.02 s | 20 % | 93 % |
| hard (15x15, 50 islands) | 3/3 solved, 0.01-1.7 s | 0 % | 60 % |
