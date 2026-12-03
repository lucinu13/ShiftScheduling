"""Command-line entry point.

    python main.py solve --algo astar          # one schedule, printed
    python main.py solve --algo genetic --seed 3 --save schedule.csv
    python main.py benchmark --seeds 10        # compare every method
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

from shift_scheduling.astar import astar_schedule
from shift_scheduling.genetic import GeneticConfig, genetic_schedule
from shift_scheduling.greedy import greedy_schedule
from shift_scheduling.problem import evaluate, load_problem, violations
from shift_scheduling.qlearning import QLearningConfig, q_learning_schedule
from shift_scheduling.report import format_hours, format_schedule, save_schedule_csv

ROOT = Path(__file__).parent
ALGORITHMS = ("greedy", "astar", "qlearning", "genetic", "exact")


def solve_once(problem, algo: str, seed: int = 0, ordering: str = "most-constrained"):
    """Returns (schedule, extra info). Raises if the method finds nothing."""
    if algo == "greedy":
        return greedy_schedule(problem, ordering), {}
    if algo == "astar":
        result = astar_schedule(problem, ordering)
        if result.schedule is None:
            raise RuntimeError(f"A* stopped after {result.expansions} expansions "
                               "without a complete schedule")
        return result.schedule, {"expansions": result.expansions,
                                 "optimal_proof": result.optimal_proof}
    if algo == "qlearning":
        return q_learning_schedule(problem, QLearningConfig(seed=seed), ordering)
    if algo == "genetic":
        return genetic_schedule(problem, GeneticConfig(seed=seed))
    if algo == "exact":
        from shift_scheduling.exact import exact_schedule
        return exact_schedule(problem), {}
    raise ValueError(algo)


def cmd_solve(args) -> None:
    problem = load_problem(args.workers, args.shifts)
    start = time.perf_counter()
    schedule, info = solve_once(problem, args.algo, args.seed, args.ordering)
    elapsed = time.perf_counter() - start
    errors = violations(problem, schedule)
    m = evaluate(problem, schedule)

    print(format_schedule(problem, schedule))
    print("\n" + format_hours(problem, m))
    print(f"\nAlgorithm         : {args.algo} (ordering: {args.ordering}, seed: {args.seed})")
    print(f"Time              : {elapsed:.2f} s")
    print(f"Hard constraints  : {'all satisfied' if not errors else f'{len(errors)} VIOLATED'}")
    print(f"Coverage          : {m.coverage:.1f}% ({m.uncovered} shifts uncovered)")
    print(f"Deficit           : {m.deficit_hours} h ({m.workers_below_min} workers below minimum)")
    print(f"Cost              : {m.cost:g}")
    print(f"Lower bound (H<M) : deficit >= {problem.deficit_lower_bound()} h "
          f"({problem.total_shift_hours} shift hours vs {problem.total_min_hours} minimum hours)")
    if "expansions" in info:
        print(f"A* expansions     : {info['expansions']} "
              f"({'optimal' if info['optimal_proof'] else 'not proven optimal'})")
    for e in errors:
        print("  -", e)
    if args.save:
        save_schedule_csv(problem, schedule, args.save)
        print(f"Saved to {args.save}")


def cmd_benchmark(args) -> None:
    problem = load_problem(args.workers, args.shifts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = [("Greedy (CSV order)", "greedy", "input", [0]),
            ("Greedy (most-constrained first)", "greedy", "most-constrained", [0]),
            ("A* (CSV order)", "astar", "input", [0]),
            ("A* (most-constrained first)", "astar", "most-constrained", [0]),
            ("Q-learning", "qlearning", "most-constrained", list(range(args.seeds))),
            ("Genetic algorithm", "genetic", "most-constrained", list(range(args.seeds)))]
    if not args.no_exact:
        runs.append(("Exact MILP (reference)", "exact", "most-constrained", [0]))

    rows, curves, optimum = [], {}, None
    for label, algo, ordering, seeds in runs:
        costs, metrics, times, best = [], [], [], None
        note = ""
        for seed in seeds:
            start = time.perf_counter()
            try:
                schedule, info = solve_once(problem, algo, seed, ordering)
            except ImportError as exc:
                note = str(exc)
                break
            except RuntimeError as exc:
                note = str(exc)
                times.append(time.perf_counter() - start)
                break
            times.append(time.perf_counter() - start)
            assert not violations(problem, schedule), f"{label} broke a hard constraint"
            m = evaluate(problem, schedule)
            costs.append(m.cost)
            metrics.append(m)
            if best is None or m.cost < best[1].cost:
                best = (schedule, m)
            if "episode_costs" in info and seed == 0:
                curves["Q-learning (cost of each training episode)"] = info["episode_costs"]
            if "best_cost_per_generation" in info and seed == 0:
                curves["Genetic (best cost per generation)"] = info["best_cost_per_generation"]
            if info.get("optimal_proof"):
                note = f"proven optimal, {info['expansions']} nodes expanded"
            elif "expansions" in info:
                note = f"{info['expansions']} nodes expanded"
        if algo == "exact" and best:
            optimum = best[1].cost
        if best:
            name = f"schedule_{algo}" + (f"_{ordering}" if algo in ("greedy", "astar") else "")
            save_schedule_csv(problem, best[0], out / f"{name}.csv")
        rows.append((label, seeds, costs, metrics, times, note))
        print(f"  done: {label}", file=sys.stderr)

    if optimum is None:  # fall back to A* proof if SciPy is missing
        for label, _, costs, _, _, note in rows:
            if note.startswith("proven optimal") and costs:
                optimum = costs[0]

    lines = [
        "# Benchmark",
        "",
        f"Instance: {len(problem.workers)} workers, {len(problem.shifts)} shifts, "
        f"{problem.total_shift_hours} shift hours vs {problem.total_min_hours} "
        f"contractual minimum hours.",
        f"Simple lower bound on the deficit: {problem.deficit_lower_bound()} h. "
        f"Optimal cost: {optimum if optimum is not None else 'unknown'}.",
        "",
        "Cost = 100 x uncovered shifts + 10 x deficit hours (lower is better). "
        "All schedules satisfy every hard constraint.",
        "",
        "| Method | Runs | Best cost | Mean cost (sd) | Uncovered | Deficit (h) | Below min | Time (s) | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, seeds, costs, metrics, times, note in rows:
        if not costs:
            lines.append(f"| {label} | 0 | - | - | - | - | - | "
                         f"{statistics.mean(times) if times else 0:.2f} | {note} |")
            continue
        sd = statistics.pstdev(costs) if len(costs) > 1 else 0.0
        mean_of = lambda attr: statistics.mean(getattr(m, attr) for m in metrics)
        lines.append(
            f"| {label} | {len(costs)} | {min(costs):g} | {statistics.mean(costs):.0f} ({sd:.0f}) | "
            f"{mean_of('uncovered'):.1f} | {mean_of('deficit_hours'):.1f} | "
            f"{mean_of('workers_below_min'):.1f} | {statistics.mean(times):.2f} | {note} |")
    table = "\n".join(lines) + "\n"
    (out / "benchmark.md").write_text(table, encoding="utf-8")
    print(table)

    if curves and not args.no_plot:
        try:
            _plot(curves, optimum, out / "convergence.png")
        except ImportError:
            print("matplotlib not installed: skipping plot", file=sys.stderr)


def _plot(curves: dict, optimum, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.8))
    if len(curves) == 1:
        axes = [axes]
    for ax, (title, values) in zip(axes, curves.items()):
        if "episode" in title:
            window = 50
            smooth = [statistics.mean(values[max(0, i - window + 1):i + 1])
                      for i in range(len(values))]
            ax.plot(values, color="#9db4c0", linewidth=0.6, label="per episode")
            ax.plot(smooth, color="#1f4e79", linewidth=1.8, label=f"moving average ({window})")
            ax.set_xlabel("Episode")
        else:
            ax.plot(values, color="#1f4e79", linewidth=1.8, label="best in population")
            ax.set_xlabel("Generation")
        if optimum is not None:
            ax.axhline(optimum, color="#c0392b", linestyle="--", linewidth=1, label="optimum")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Cost (lower is better)")
        ax.set_yscale("log")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}", file=sys.stderr)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Weekly staff scheduling with A*, "
                                     "Q-learning and a genetic algorithm.")
    parser.add_argument("--workers", default=ROOT / "data" / "workers.csv")
    parser.add_argument("--shifts", default=ROOT / "data" / "shifts.csv")
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="build and print one schedule")
    p_solve.add_argument("--algo", choices=ALGORITHMS, default="astar")
    p_solve.add_argument("--seed", type=int, default=0)
    p_solve.add_argument("--ordering", choices=("most-constrained", "input"),
                         default="most-constrained")
    p_solve.add_argument("--save", help="write the schedule to this CSV file")
    p_solve.set_defaults(func=cmd_solve)

    p_bench = sub.add_parser("benchmark", help="compare all methods")
    p_bench.add_argument("--seeds", type=int, default=10)
    p_bench.add_argument("--out", default=ROOT / "results")
    p_bench.add_argument("--no-exact", action="store_true", help="skip the MILP reference")
    p_bench.add_argument("--no-plot", action="store_true")
    p_bench.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
