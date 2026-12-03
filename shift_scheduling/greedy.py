"""Greedy baseline.

Visits shifts in a fixed order and gives each one to the eligible worker who
is furthest below their weekly minimum (ties: most spare hours, then index).
One pass, no backtracking: it is the reference every other method must beat.
"""
from __future__ import annotations

from .problem import PartialAssignment, Problem, Schedule, shift_order


def greedy_schedule(problem: Problem, ordering: str = "most-constrained") -> Schedule:
    state = PartialAssignment(problem)
    schedule: Schedule = [None] * len(problem.shifts)
    for s in shift_order(problem, ordering):
        eligible = state.eligible(s)
        if not eligible:
            continue
        w = max(eligible, key=lambda w: (state.remaining_min(w),
                                         problem.workers[w].max_hours - state.hours[w],
                                         -w))
        schedule[s] = w
        state.assign(s, w)
    return schedule
