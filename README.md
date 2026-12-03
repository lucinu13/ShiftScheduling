# Staff shift scheduling with search, reinforcement learning and evolution

Building a weekly rota for a coffee shop is a constrained combinatorial problem:
each shift needs a person with the right role, people are only available on
certain days and times, and everyone has a contractual minimum and maximum of
weekly hours. This project formulates the problem once and solves it with three
classic AI techniques - **A\* search**, **tabular Q-learning** and a **genetic
algorithm** - plus a greedy baseline and an exact MILP solver used only as a
reference, so every method can be measured against the true optimum.

The instance comes from a real café: 26 employees (names anonymised as
`W01`-`W26`) and 94 weekly shifts across three roles (supervisor, barista,
cashier).

## Key results

| Method | Best cost | Mean cost over 10 seeds | Time |
|---|---|---|---|
| Greedy, CSV order | 360 | - | < 0.01 s |
| Greedy, most-constrained shift first | 240 | - | < 0.01 s |
| A\*, CSV order | no solution within 200 000 expansions | - | 21 s |
| **A\*, most-constrained shift first** | **120 (proven optimal)** | - | 0.4 s |
| Q-learning (tuned) | 120 | 234 (sd 57) | 2.7 s |
| **Genetic algorithm** | **120** | **120 (sd 0)** | 1.3 s |
| Exact MILP (reference, HiGHS) | 120 | - | 0.3 s |

Cost = 100 per uncovered shift + 10 per hour a worker is below their minimum.
Every schedule produced by every method satisfies all hard constraints. Full
table: [`results/benchmark.md`](results/benchmark.md).

What the experiments show:

1. **The instance has no perfect solution.** The shifts add up to 610 hours
   but the contractual minimums add up to 620, so at least 10 hours of deficit
   are unavoidable. The exact solver shows the real optimum is **12 hours**
   (cost 120): role and availability constraints make the simple bound
   unreachable.
2. **Variable ordering matters more than the search algorithm.** The same A\*
   with the same admissible heuristic fails to finish in 200 000 expansions
   when it visits shifts in file order, but proves optimality in 6 421
   expansions when it fills the hardest-to-staff shifts (fewest eligible
   workers, i.e. weekend shifts) first. The greedy baseline improves from 360
   to 240 with the same change.
3. **The genetic algorithm with a repair operator is the most robust
   stochastic method**: it reached the optimum in all 10 runs, typically within
   15 generations.
4. **Tabular Q-learning is the weakest fit for this problem.** Almost every
   state (worker hours after *k* shifts) is visited only once, so the Q-table
   cannot generalise. It occasionally finds the optimum, but its mean cost is
   about twice the optimum. Hyper-parameter tuning also illustrates selection
   bias: the best configuration scored 160 on the tuning seeds but 234 on
   unseen seeds.

![Convergence of Q-learning and the genetic algorithm](results/convergence.png)

*Left: cost of the schedule built in each Q-learning training episode (the
plateau above the optimum is partly the residual exploration rate). Right:
best individual in the genetic algorithm population per generation.*

## Problem formulation

**Data** - [`data/workers.csv`](data/workers.csv): available days, time slot
(`morning`, `afternoon` or `full`), min/max weekly hours and skills.
[`data/shifts.csv`](data/shifts.csv): day, slot, role and duration of each
shift that must be staffed.

**Hard constraints** (never violated):

1. a worker is only assigned on days they are available;
2. ... only in the time slot they are available for;
3. ... only to roles they are qualified for;
4. a worker takes at most one shift per day;
5. a worker never exceeds their maximum weekly hours.

**Objective** (minimised, identical for all methods):

```
cost = 100 * uncovered_shifts + 10 * sum over workers of max(0, min_hours - assigned_hours)
```

Covering shifts is prioritised over meeting minimums: one uncovered shift costs
as much as 10 hours of deficit.

## Methods

### Greedy baseline - [`greedy.py`](shift_scheduling/greedy.py)
One pass over the shifts; each goes to the eligible worker furthest below
their minimum.

### A\* search - [`astar.py`](shift_scheduling/astar.py)
- **State**: the first *k* shifts have been decided. Two partial schedules are
  merged when every worker has the same hours and works on the same days,
  because nothing else affects the future.
- **Actions**: assign the next shift to an eligible worker, or leave it empty.
- **g(n)**: 100 x shifts left uncovered so far.
- **h(n)**: 10 x a lower bound on the final deficit, the maximum of
  (a) current deficit minus the hours of all remaining shifts, and
  (b) the sum over workers of what they still miss minus the most hours they
  could still get (at most one remaining shift per free day).
  Both bounds never overestimate, so *h* is **admissible** and A\* returns an
  optimal schedule when it finishes. A `weight` parameter turns it into
  Weighted A\* (cost guaranteed within `weight` x optimum) for larger instances.

### Q-learning - [`qlearning.py`](shift_scheduling/qlearning.py)
- **MDP**: one step per shift; state = (*k*, hours of every worker); actions =
  eligible workers or leave uncovered.
- **Reward**: -100 for an uncovered shift plus a potential-based shaping term,
  10 x (deficit before - deficit after). With gamma = 1 the shaping terms
  telescope, so the episode return equals a constant minus the schedule cost:
  maximising return is exactly minimising the shared objective.
- epsilon-greedy exploration restricted to valid actions; hyper-parameters
  chosen with [`tune_qlearning.py`](tune_qlearning.py) (random search, separate
  tuning and test seeds).

### Genetic algorithm - [`genetic.py`](shift_scheduling/genetic.py)
- Individual = complete schedule; fitness = -cost (ties: more even hours).
- Tournament selection, one-point crossover, per-gene mutation, elitism (2).
- A **repair operator** removes any assignment that breaks a hard constraint
  and refills empty shifts with eligible workers, favouring those below their
  minimum. Every individual is therefore always valid.

### Exact reference - [`exact.py`](shift_scheduling/exact.py)
Mixed-integer linear program solved with HiGHS through SciPy. Not one of the
compared techniques; it only certifies the optimum.

## How to run

Requires Python 3.9+. The solvers use only the standard library; SciPy (exact
solver) and Matplotlib (plot) are optional.

```bash
pip install -r requirements.txt          # optional extras

python main.py solve --algo astar        # print an optimal rota and hours per worker
python main.py solve --algo genetic --seed 3 --save rota.csv
python main.py solve --algo astar --ordering input   # see the ordering effect
python main.py benchmark --seeds 10      # regenerates results/
python tune_qlearning.py --trials 30     # hyper-parameter search (~2-3 min)
python -m unittest discover tests        # tests
```

## Repository structure

```
shift_scheduling/
    problem.py      data model, loading, constraints, objective, shift ordering
    greedy.py       baseline
    astar.py        A* with admissible heuristic
    qlearning.py    tabular Q-learning
    genetic.py      genetic algorithm with repair
    exact.py        MILP reference (optional, SciPy)
    report.py       printing / CSV export
main.py             command-line interface (solve, benchmark)
tune_qlearning.py   random search for Q-learning
data/               anonymised instance
results/            benchmark table, plot, best schedule of each method
tests/              unit tests
```

## Limitations and future work

- The rota is weekly; repeating it for a month gives no rotation, which can be
  unfair to workers with full availability. A monthly model with fairness
  across weeks is the natural next step.
- Employee preferences, consecutive days off and rest between shifts are not
  modelled.
- Results come from a single real instance. Generating synthetic instances of
  increasing size would show where exact A\* stops scaling and where the
  genetic algorithm or Weighted A\* become necessary.
- Tabular Q-learning does not transfer to a new week or new staff. A policy
  over features (e.g. a neural network scoring worker-shift pairs) would be
  needed for that.

## Background and authors

Originally developed as the final project of the Artificial Intelligence course
(BSc Computer Engineering, Universitat de Barcelona, 2025-26) by Ana Blanco,
Lucía Nuez, Francesc Curto and Pau Llurba. This repository is a cleaned-up and
extended version: a single shared problem model and objective for all methods,
an admissible A\* heuristic with correct state merging, a Q-learning reward
aligned with the objective, elitism in the genetic algorithm, an exact
reference solver, tests and a reproducible benchmark.
