# Benchmark

Instance: 26 workers, 94 shifts, 610 shift hours vs 620 contractual minimum hours.
Simple lower bound on the deficit: 10 h. Optimal cost: 120.

Cost = 100 x uncovered shifts + 10 x deficit hours (lower is better). All schedules satisfy every hard constraint.

| Method | Runs | Best cost | Mean cost (sd) | Uncovered | Deficit (h) | Below min | Time (s) | Notes |
|---|---|---|---|---|---|---|---|---|
| Greedy (CSV order) | 1 | 360 | 360 (0) | 1.0 | 26.0 | 4.0 | 0.00 |  |
| Greedy (most-constrained first) | 1 | 240 | 240 (0) | 0.0 | 24.0 | 4.0 | 0.00 |  |
| A* (CSV order) | 0 | - | - | - | - | - | 24.18 | A* stopped after 200001 expansions without a complete schedule |
| A* (most-constrained first) | 1 | 120 | 120 (0) | 0.0 | 12.0 | 2.0 | 0.44 | proven optimal, 6421 nodes expanded |
| Q-learning | 10 | 120 | 234 (57) | 0.0 | 23.4 | 3.9 | 2.74 |  |
| Genetic algorithm | 10 | 120 | 120 (0) | 0.0 | 12.0 | 2.0 | 1.30 |  |
| Exact MILP (reference) | 1 | 120 | 120 (0) | 0.0 | 12.0 | 1.0 | 0.26 |  |
