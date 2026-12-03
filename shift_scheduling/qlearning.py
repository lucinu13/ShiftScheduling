"""Tabular Q-learning.

The schedule is built as an episode: one decision per shift, in visiting order.

State (Q-table key): (position k, accumulated hours of every worker).
    The environment also tracks which days each worker already works, so that
    only valid actions are offered; it is not part of the key, which keeps the
    table smaller.
Actions: any worker who can legally take the shift, or ``None`` (leave it
    uncovered) - ``None`` is always available so an episode never gets stuck.
Reward: -UNCOVERED_COST for leaving a shift uncovered, plus a potential-based
    shaping term DEFICIT_COST * (deficit before - deficit after).
    With gamma = 1 the shaping telescopes, so the return of a whole episode is
    exactly ``DEFICIT_COST * initial_deficit - cost(schedule)``: maximising the
    return is the same as minimising the shared objective, and the agent still
    gets feedback after every step instead of only at the end.

Limitation (by design of tabular methods): almost every state is visited once,
so the Q-table does not generalise to new weeks or new staff. The learned
policy is specific to this instance.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .problem import (DEFICIT_COST, UNCOVERED_COST, PartialAssignment, Problem,
                      Schedule, shift_order)


@dataclass
class QLearningConfig:
    # Defaults = best configuration found by tune_qlearning.py
    alpha: float = 0.166          # learning rate
    gamma: float = 1.0            # episodic task; 1.0 keeps the shaping exact
    episodes: int = 3000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.077
    epsilon_decay: float = 0.9884  # multiplied after every episode
    seed: int = 0


def _key(k: int, state: PartialAssignment) -> tuple:
    return (k, tuple(state.hours))


def _actions(state: PartialAssignment, s: int) -> list[Optional[int]]:
    return state.eligible(s) + [None]


def _greedy(q: dict, key: tuple, actions: list, state: PartialAssignment) -> Optional[int]:
    """Best action by Q-value; ties go to the worker furthest below their minimum."""
    values = q.get(key, {})
    return max(actions, key=lambda a: (values.get(a, 0.0),
                                       -1 if a is None else state.remaining_min(a)))


def _step(state: PartialAssignment, s: int, action: Optional[int]) -> float:
    if action is None:
        return -UNCOVERED_COST
    before = state.deficit()
    state.assign(s, action)
    return DEFICIT_COST * (before - state.deficit())


def train_q_learning(problem: Problem, config: QLearningConfig = QLearningConfig(),
                     ordering: str = "most-constrained") -> tuple[dict, list[float]]:
    """Returns the Q-table and the cost of the schedule built in each episode."""
    rng = random.Random(config.seed)
    order = shift_order(problem, ordering)
    q: dict[tuple, dict] = {}
    epsilon = config.epsilon_start
    history = []

    for _ in range(config.episodes):
        state = PartialAssignment(problem)
        uncovered = 0
        for k, s in enumerate(order):
            key = _key(k, state)
            actions = _actions(state, s)
            if rng.random() < epsilon:
                action = rng.choice(actions)
            else:
                action = _greedy(q, key, actions, state)
            reward = _step(state, s, action)
            uncovered += action is None

            if k + 1 < len(order):
                next_values = q.get(_key(k + 1, state), {})
                next_actions = _actions(state, order[k + 1])
                future = max(next_values.get(a, 0.0) for a in next_actions)
            else:
                future = 0.0  # terminal state
            values = q.setdefault(key, {})
            old = values.get(action, 0.0)
            values[action] = old + config.alpha * (reward + config.gamma * future - old)

        history.append(UNCOVERED_COST * uncovered + DEFICIT_COST * state.deficit())
        epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay)

    return q, history


def q_learning_schedule(problem: Problem, config: QLearningConfig = QLearningConfig(),
                        ordering: str = "most-constrained") -> tuple[Schedule, dict]:
    """Train, then build the final schedule following the greedy policy."""
    q, history = train_q_learning(problem, config, ordering)
    order = shift_order(problem, ordering)
    state = PartialAssignment(problem)
    schedule: Schedule = [None] * len(problem.shifts)
    for k, s in enumerate(order):
        action = _greedy(q, _key(k, state), _actions(state, s), state)
        if action is not None:
            state.assign(s, action)
        schedule[s] = action
    info = {"q_states": len(q), "episode_costs": history}
    return schedule, info
