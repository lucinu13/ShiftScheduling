"""Random search over Q-learning hyperparameters.

Each configuration is scored on a set of *tuning* seeds; the best one is then
re-run on different *test* seeds, so the reported number is not inflated by
having picked the luckiest configuration.

    python tune_qlearning.py --trials 30
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from shift_scheduling.problem import evaluate, load_problem
from shift_scheduling.qlearning import QLearningConfig, q_learning_schedule

ROOT = Path(__file__).parent


def sample(rng: random.Random) -> QLearningConfig:
    return QLearningConfig(
        alpha=round(rng.uniform(0.05, 0.9), 3),
        gamma=round(rng.choice([1.0, 1.0, rng.uniform(0.8, 0.99)]), 3),
        episodes=rng.choice([500, 1000, 2000, 3000]),
        epsilon_start=1.0,
        epsilon_min=round(rng.uniform(0.0, 0.1), 3),
        epsilon_decay=round(rng.uniform(0.98, 0.999), 4),
    )


def mean_cost(problem, config: QLearningConfig, seeds) -> float:
    return statistics.mean(
        evaluate(problem, q_learning_schedule(problem, replace(config, seed=s))[0]).cost
        for s in seeds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--out", default=ROOT / "results" / "qlearning_tuning.csv")
    args = parser.parse_args()

    problem = load_problem(ROOT / "data" / "workers.csv", ROOT / "data" / "shifts.csv")
    rng = random.Random(2025)
    tune_seeds, test_seeds = [100, 101, 102], list(range(10))

    trials = [QLearningConfig()] + [sample(rng) for _ in range(args.trials - 1)]
    results = []
    for i, cfg in enumerate(trials, 1):
        score = mean_cost(problem, cfg, tune_seeds)
        results.append((score, cfg))
        print(f"[{i:>2}/{len(trials)}] mean cost {score:7.1f}  {asdict(cfg)}")

    results.sort(key=lambda r: r[0])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        fields = ["tuning_mean_cost"] + [k for k in asdict(QLearningConfig()) if k != "seed"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for score, cfg in results:
            row = {k: v for k, v in asdict(cfg).items() if k != "seed"}
            writer.writerow({"tuning_mean_cost": round(score, 1), **row})

    best_score, best = results[0]
    test = mean_cost(problem, best, test_seeds)
    print(f"\nBest configuration: {asdict(best)}")
    print(f"Mean cost on tuning seeds {tune_seeds}: {best_score:.1f}")
    print(f"Mean cost on unseen test seeds 0-9 : {test:.1f}")
    print(f"Saved all trials to {args.out}")


if __name__ == "__main__":
    main()
