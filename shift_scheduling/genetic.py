"""Genetic algorithm with a repair operator.

Individual : a complete schedule (one gene per shift: worker index or None).
Fitness    : -cost(schedule), using the shared objective; ties are broken in
             favour of a more even distribution of hours.
Repair     : after crossover/mutation, any assignment that breaks a hard
             constraint is removed, and empty shifts are refilled with eligible
             workers, preferring whoever is furthest below their minimum.
             Every individual in the population is therefore always valid.
Selection  : tournament of size 3. The best ``elite`` individuals are copied
             unchanged into the next generation (elitism), so the best
             solution can never be lost.
Crossover  : one-point on the gene sequence.
Mutation   : each gene is reassigned to a random eligible worker with
             probability ``mutation_rate``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .problem import PartialAssignment, Problem, Schedule, evaluate


@dataclass
class GeneticConfig:
    population: int = 50
    generations: int = 200
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament: int = 3
    elite: int = 2
    seed: int = 0


def _fitness(problem: Problem, schedule: Schedule) -> tuple[float, float]:
    m = evaluate(problem, schedule)
    return (-m.cost, -m.hours_variance)  # compared lexicographically


def repair(problem: Problem, genes: list[Optional[int]], rng: random.Random) -> Schedule:
    state = PartialAssignment(problem)
    schedule: Schedule = [None] * len(genes)
    # 1) keep every gene that is still valid given the genes kept before it
    for s, w in enumerate(genes):
        if w is not None and w in state.eligible(s):
            schedule[s] = w
            state.assign(s, w)
    # 2) refill empty shifts, hardest-to-fill first
    empty = [s for s, w in enumerate(schedule) if w is None]
    empty.sort(key=lambda s: len(problem.candidates[s]))
    for s in empty:
        eligible = state.eligible(s)
        if not eligible:
            continue
        neediest = max(state.remaining_min(w) for w in eligible)
        if neediest > 0:
            choices = [w for w in eligible if state.remaining_min(w) == neediest]
        else:
            choices = eligible
        w = rng.choice(choices)
        schedule[s] = w
        state.assign(s, w)
    return schedule


def _random_individual(problem: Problem, rng: random.Random) -> Schedule:
    state = PartialAssignment(problem)
    schedule: Schedule = [None] * len(problem.shifts)
    order = list(range(len(problem.shifts)))
    rng.shuffle(order)
    for s in order:
        eligible = state.eligible(s)
        if eligible:
            w = rng.choice(eligible)
            schedule[s] = w
            state.assign(s, w)
    return schedule


def _tournament(pop, scores, k: int, rng: random.Random) -> Schedule:
    picks = rng.sample(range(len(pop)), k)
    return pop[max(picks, key=lambda i: scores[i])]


def _mutate(problem: Problem, genes: Schedule, rate: float, rng: random.Random) -> list:
    out = list(genes)
    for s in range(len(out)):
        if rng.random() < rate:
            cands = problem.candidates[s]
            out[s] = rng.choice(cands) if cands else None  # repair fixes conflicts
    return out


def genetic_schedule(problem: Problem, config: GeneticConfig = GeneticConfig()
                     ) -> tuple[Schedule, dict]:
    rng = random.Random(config.seed)
    pop = [_random_individual(problem, rng) for _ in range(config.population)]
    best_cost_per_generation = []

    for _ in range(config.generations):
        scores = [_fitness(problem, ind) for ind in pop]
        ranked = sorted(range(len(pop)), key=lambda i: scores[i], reverse=True)
        best_cost_per_generation.append(-scores[ranked[0]][0])

        next_pop = [pop[i] for i in ranked[:config.elite]]
        while len(next_pop) < config.population:
            p1 = _tournament(pop, scores, config.tournament, rng)
            p2 = _tournament(pop, scores, config.tournament, rng)
            if rng.random() < config.crossover_rate:
                cut = rng.randint(1, len(p1) - 1)
                children = [p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]]
            else:
                children = [list(p1), list(p2)]
            for child in children:
                child = _mutate(problem, child, config.mutation_rate, rng)
                next_pop.append(repair(problem, child, rng))
        pop = next_pop[:config.population]

    scores = [_fitness(problem, ind) for ind in pop]
    best = max(range(len(pop)), key=lambda i: scores[i])
    best_cost_per_generation.append(-scores[best][0])
    return pop[best], {"best_cost_per_generation": best_cost_per_generation}
