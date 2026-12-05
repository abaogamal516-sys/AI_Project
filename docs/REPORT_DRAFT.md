# Hashiwokakero (Bridges) Puzzle Solver: Project Report (draft)

**Course:** AI310 / CS361 Artificial Intelligence, Fall 2026 · **Project 10**
**Algorithms:** Backtracking Search, Genetic Algorithm (GA), Memetic Algorithm (MA)

> **How to use this draft.** Sections 1, 2, 5, 6 and 7 contain the technical content and the *real* measured results of this
> code base. Parts marked **[TEAM TO WRITE]** must be written by the team members themselves (literature review, similar
> applications, roles, screenshots, personal reflections). Replace this note before submitting. Rewrite the technical
> sections in your own words after you have understood the code; you will be asked to explain it.

---

## 0. Team and roles  **[TEAM TO WRITE]**

| Member | Role / contribution | Files |
|---|---|---|
| | | |

State honestly which tools were used (for example: "an AI assistant was used to help draft the code base, which the team then
reviewed, tested and can explain"), as the course instructions allow AI tools for support.

---

## 1. Project idea

Hashiwokakero ("build bridges") is a logic puzzle on a grid. Some cells are *islands* carrying a number from 1 to 8. The
player must connect the islands with horizontal or vertical bridges so that:

1. each island has exactly as many bridges as its number;
2. two islands are joined by at most two bridges;
3. bridges do not cross each other and do not pass over other islands;
4. all islands form a single connected network.

The puzzle is a constraint-satisfaction and combinatorial-search problem (it is known to be NP-complete **[TEAM: cite the
source you found]**), which makes it a good test bed for comparing a complete search method (Backtracking) with two
stochastic population-based methods (GA and MA).

**Objectives:** build one program that (a) represents and validates puzzles, (b) solves them with three different
algorithms, (c) lets a user enter or load a puzzle, pick an algorithm and watch the solution being built, and (d) compares
the three algorithms experimentally.

## 2. Main functionalities

* Load a puzzle from a text file, build one by clicking on a grid of chosen size, or generate a random solvable puzzle.
* Choose Backtracking, GA or MA and tune the GA/MA parameters (population, generations, mutation, crossover,
  local-search rate and steps, time limit).
* Live visualisation of the partial solution; islands are coloured green (correct), orange (too few bridges) or red (too
  many); crossing bridges are drawn in red; a fitness curve is shown for GA/MA.
* Statistics: time, nodes explored (Backtracking) or generations and best fitness (GA/MA); Stop button.
* Terminal mode (`python main.py --solve FILE --algo bt|ga|ma`) and an experiment script that produces the results below.

## 3. Similar applications in the market  **[TEAM TO WRITE]**

Search for 3-4 existing Hashiwokakero / "Bridges" games or solvers (mobile apps, websites, puzzle collections). For each:
name, what it does, whether it solves or only plays, and how this project differs. Add the links you used.

## 4. Literature review  **[TEAM TO WRITE]**

One paper per team member (4-6 papers in total). For each paper write, in your own words: citation, problem, method, result
and how it relates to this project. Suggested search keywords: *Hashiwokakero NP-complete*, *constraint satisfaction
backtracking*, *genetic algorithm constraint puzzles*, *memetic algorithm*, *hybrid evolutionary algorithm local search*.

## 5. Dataset

There is no standard public benchmark that we used, so the puzzles are produced by our own generator
(`src.puzzle.generate_puzzle`). It grows a random connected network of islands joined by straight bridges, optionally adds
extra bridges (loops) and doubles some of them, then writes the final bridge counts as island numbers. Every puzzle
therefore has **at least one solution** (uniqueness is *not* guaranteed). Seeds are fixed, so the puzzles can be regenerated.

| Level | Grid | Islands | Candidate bridges | Crossing pairs | File |
|---|---|---|---|---|---|
| tiny | 3x4 | 3 | 2 | 0 | `puzzles/tiny.txt` (hand-made) |
| easy | 8x8 | 14 | 16 | 0 | `puzzles/easy.txt` (seed 101) |
| medium | 11x11 | 30 | 41 | 4 | `puzzles/medium.txt` (seed 202) |
| hard | 15x15 | 50 | 72 | 21 | `puzzles/hard.txt` (seed 303) |

For the experiments each level uses 3 instances: the file above and two more puzzles of the same size (seeds + 1 and + 2).
If you also use puzzles from a public collection, add them to `puzzles/` and cite their source here.

## 6. Algorithms and experiments

### 6.1 Common representation

A *solution* is a list with one value in {0, 1, 2} for every candidate bridge (a pair of neighbouring islands with no
island between them). The violated constraints are measured as:

* **capacity errors** = sum over islands of |bridges - number|,
* **crossings** = number of crossing bridge pairs that are both built,
* **components** = number of separate networks (union-find); a solved puzzle has exactly 1.

### 6.2 Backtracking search (`src/backtracking.py`)

Depth-first search over the edges, trying 2, 1, 0 bridges. Edges of the most constrained islands (number large compared with
their number of neighbours) are decided first. A branch is cut when

* **P1** an island already has too many bridges,
* **P2** an island can no longer reach its number even if all its open edges were doubled,
* **P3** the edge would cross a built bridge (it is forced to 0),
* **P4** the islands can no longer be connected using built bridges plus edges that are still open.

```mermaid
flowchart TD
    A[Start: all edges undecided] --> B{All edges decided?}
    B -- yes --> C[Solution found]
    B -- no --> D[Take next edge e]
    D --> E[Try value v = 2, 1, 0]
    E --> F[Apply v and update degrees, blocked edges]
    F --> G{P1 to P4 still satisfied?}
    G -- yes --> H[Recurse on next edge]
    H --> I{Success?}
    I -- yes --> C
    I -- no --> J[Undo v]
    G -- no --> J
    J --> K{More values?}
    K -- yes --> E
    K -- no --> L[Backtrack: return failure]
```

### 6.3 Genetic Algorithm (`src/genetic.py`)

* **Chromosome:** the solution list. **Fitness (penalty, minimise):** `capacity + 3 x crossings + 4 x (components - 1)`;
  0 means solved.
* **Initial population:** half random, half built by a randomised greedy constructor that adds bridges until each island's
  number is met without creating crossings (this keeps diversity and gives the search a good start).
* **Selection:** tournament (k = 3). **Crossover:** uniform (one-point is also implemented), rate 0.8.
  **Mutation:** each gene changes with probability 1 / (number of edges). **Elitism:** the 2 best individuals survive.
* **Stop:** fitness 0, generation limit or time limit.

### 6.4 Memetic Algorithm (`src/memetic.py`)

The MA is the GA plus **local search** applied to 30 % of the offspring before they enter the next generation (Lamarckian:
the improved chromosome replaces the original). The local search is steepest descent restricted to *focus edges* (edges
touching an island with a wrong bridge count or involved in a crossing): it applies the best single-bridge change; when no
single change helps it tries changing two neighbouring edges together (needed e.g. when adding a bridge overfills the
neighbour). At most 10 steps per individual.

```mermaid
flowchart TD
    A[Random + greedy initial population, local search on some] --> B[Evaluate fitness]
    B --> C{fitness 0 or limit reached?}
    C -- yes --> Z[Return best]
    C -- no --> D[Keep elite individuals]
    D --> E[Tournament selection of two parents]
    E --> F[Crossover and mutation]
    F --> G{random below local-search rate?}
    G -- yes --> H[Steepest-descent local search]
    G -- no --> I[Add child to new population]
    H --> I
    I --> J{population full?}
    J -- no --> E
    J -- yes --> B
```

(The GA flowchart is the same without the local-search step.)

### 6.5 Experimental setup

* 3 levels x 3 instances. Backtracking: 1 run (deterministic). GA and MA: 10 runs per instance with seeds 1000-1009.
* GA: population 100, up to 500 generations. MA: population 50, up to 200 generations, local-search rate 0.3, 10 steps.
* Time limit 15 s per GA/MA run. "backtracking-basic" is Backtracking with only P1 and P3 (no P2, no P4), limited to 20 s
  (10 s on the hard level), used as an ablation.
* Success = the returned solution passes `puzzle.is_solved`. Raw data: `docs/results.csv`; reproduce with
  `python experiments.py` (all numbers below come from that file).

### 6.6 Results

| Level | Algorithm | Runs | Success % | Mean time (s) | Mean effort when solved |
|---|---|---|---|---|---|
| easy | Backtracking | 3 | 100 | 0.001 | 161 nodes |
| easy | Backtracking (basic) | 3 | 100 | 1.011 | 264,432 nodes |
| easy | GA | 30 | 100 | 0.002 | 0.3 generations |
| easy | MA | 30 | 100 | 0.027 | 0.0 generations |
| medium | Backtracking | 3 | 100 | 0.007 | 1,331 nodes |
| medium | Backtracking (basic) | 3 | 0 | 20.0 (time-out) | - |
| medium | GA | 30 | 20 | 0.845 | 76 generations |
| medium | MA | 30 | 93.3 | 0.952 | 2.7 generations |
| hard | Backtracking | 3 | 100 | 0.568 | 65,038 nodes |
| hard | Backtracking (basic) | 3 | 0 | 10.0 (time-out) | - |
| hard | GA | 30 | 0 | 1.523 | - |
| hard | MA | 30 | 60 | 8.420 | 23.5 generations |

Success per instance (runs solved out of 10): medium GA 4 / 1 / 1, medium MA 10 / 8 / 10, hard GA 0 / 0 / 0,
hard MA 5 / 8 / 5.

Charts: `docs/diagrams/success_rate.png`, `docs/diagrams/mean_time.png`, `docs/diagrams/convergence.png`.

### 6.7 Analysis

1. **Pruning is what makes Backtracking practical.** With only P1 and P3 the search needs hundreds of thousands of nodes
   on 8x8 puzzles and times out on every medium and hard puzzle; with P2 and P4 and the island ordering it solves all
   nine puzzles, the hardest in 1.7 s.
2. **Backtracking is fastest and always correct here**, and it can also prove that a puzzle has no solution. Its cost is
   exponential in the worst case, so a larger or more ambiguous puzzle can still defeat it (a 20x20 puzzle with 80 islands
   timed out after 60 s in a preliminary test).
3. **The local search is what makes the MA work.** Without it the GA reaches penalties of 2-6 on medium/hard puzzles and
   rarely finishes; the typical stuck state is two islands that are each one bridge off, which no crossover of good parents
   repairs but a short local search does. The convergence chart shows the MA's best fitness collapsing in the first
   generations while the GA improves slowly.
4. **Cost.** The MA spends much more time per generation (extra fitness evaluations inside the local search), so on hard
   puzzles its mean time per run is higher than the GA's even though it succeeds far more often.
5. **Easy puzzles are trivial for the GA** because half of the initial population is built greedily, so they are often
   solved in generation 0; the difference between GA and MA only appears on medium and hard puzzles.
6. **Limitations:** GA/MA give no optimality or "no solution" proof, they still fail on 40 % of the hard runs, and the
   puzzles come from our own generator, not from a published benchmark. Parameters were chosen by a few trial runs, not by
   a systematic search **[TEAM: if you run a parameter study, add it here]**.

## 7. Development platform

* Language: Python 3.12 (3.10 or newer required). Libraries: standard library for the solvers and the GUI (Tkinter);
  `matplotlib` for the charts.
* Version control: Git / GitHub (feature branches, pull requests). IDE: **[TEAM TO FILL]**.
* Tests: `python tests.py` (22 unit tests).

## 8. Screenshots and user manual  **[TEAM TO WRITE]**

Add screenshots of: the main window, a puzzle being solved by the GA/MA (live), a solved puzzle, and an unsolved/best-effort
result. Describe the steps to load a puzzle, choose an algorithm and read the statistics.

## 9. Conclusion  **[TEAM TO WRITE]**

Summarise what you learned and which algorithm you would use when.
