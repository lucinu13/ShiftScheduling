"""A* search over partial schedules.

State      : the first ``k`` shifts (in visiting order) have been decided.
             Two partial schedules are the same state when every worker has the
             same accumulated hours AND works on the same days; the rest of the
             history does not affect what can happen next.
Actions    : give the next shift to an eligible worker, or leave it uncovered.
g(n)       : UNCOVERED_COST * shifts left uncovered so far.
h(n)       : DEFICIT_COST * (lower bound on the final deficit), using the
             larger of two bounds that can never overestimate:
               a) global:  current deficit - hours of the remaining shifts
               b) per worker: what each worker is still missing minus the most
                  hours they could still get (one remaining shift per free day)
             At a complete schedule h(n) is exactly the deficit cost, so
             f(n) = g(n) + h(n) is the true objective.

Because h is admissible, ``weight=1`` returns an optimal schedule if the
search finishes within ``max_expansions``. ``weight > 1`` is Weighted A*: it
explores far fewer nodes and the result is guaranteed to cost at most
``weight`` times the optimum.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Optional

from .problem import (DEFICIT_COST, UNCOVERED_COST, Problem, Schedule,
                      shift_order)


@dataclass
class AStarResult:
    schedule: Optional[Schedule]
    expansions: int
    optimal_proof: bool  # True if weight == 1 and the search completed


def _per_day_capacity(problem: Problem, order: list[int]) -> list[list[list[int]]]:
    """cap[k][w][d] = longest remaining shift (positions >= k) on day d that
    worker w can cover. Used by the per-worker bound of the heuristic."""
    n, nw = len(order), len(problem.workers)
    cap = [[[0] * 7 for _ in range(nw)] for _ in range(n + 1)]
    for k in range(n - 1, -1, -1):
        s = order[k]
        shift = problem.shifts[s]
        cap[k] = [row[:] for row in cap[k + 1]]
        for w in problem.candidates[s]:
            if shift.hours > cap[k][w][shift.day]:
                cap[k][w][shift.day] = shift.hours
    return cap


def astar_schedule(problem: Problem, ordering: str = "most-constrained",
                   weight: float = 1.0, max_expansions: int = 200_000) -> AStarResult:
    order = shift_order(problem, ordering)
    n, workers = len(order), problem.workers
    remaining_hours = [0] * (n + 1)
    for k in range(n - 1, -1, -1):
        remaining_hours[k] = remaining_hours[k + 1] + problem.shifts[order[k]].hours
    cap = _per_day_capacity(problem, order)

    def h(k: int, hours: tuple[int, ...], masks: tuple[int, ...]) -> int:
        deficit = per_worker = 0
        for w, worker in enumerate(workers):
            missing = worker.min_hours - hours[w]
            if missing <= 0:
                continue
            deficit += missing
            reachable = sum(c for d, c in enumerate(cap[k][w]) if not masks[w] >> d & 1)
            per_worker += max(0, missing - reachable)
        return DEFICIT_COST * max(per_worker, deficit - remaining_hours[k])

    start_hours = tuple(0 for _ in workers)
    start_masks = tuple(0 for _ in workers)
    start = (0, start_hours, start_masks)
    best_g = {start: 0}
    parent: dict[tuple, tuple[tuple, Optional[int]]] = {}
    tie = itertools.count()
    # heap entries: (f, -depth, tie, g, state)
    frontier = [(weight * h(*start), 0, next(tie), 0, start)]
    expansions = 0

    while frontier:
        _, _, _, g, state = heapq.heappop(frontier)
        if g > best_g.get(state, float("inf")):
            continue  # stale entry
        k, hours, masks = state
        if k == n:
            return AStarResult(_rebuild(problem, order, parent, state), expansions,
                               optimal_proof=weight == 1.0)
        expansions += 1
        if expansions > max_expansions:
            break

        s = order[k]
        shift = problem.shifts[s]
        bit = 1 << shift.day
        moves: list[tuple[Optional[int], int, tuple, tuple]] = [
            (None, g + UNCOVERED_COST, hours, masks)]
        for w in problem.candidates[s]:
            if masks[w] & bit or hours[w] + shift.hours > workers[w].max_hours:
                continue
            new_hours = hours[:w] + (hours[w] + shift.hours,) + hours[w + 1:]
            new_masks = masks[:w] + (masks[w] | bit,) + masks[w + 1:]
            moves.append((w, g, new_hours, new_masks))

        for w, new_g, new_hours, new_masks in moves:
            nxt = (k + 1, new_hours, new_masks)
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                parent[nxt] = (state, w)
                f = new_g + weight * h(k + 1, new_hours, new_masks)
                heapq.heappush(frontier, (f, -(k + 1), next(tie), new_g, nxt))

    return AStarResult(None, expansions, optimal_proof=False)


def _rebuild(problem: Problem, order: list[int], parent: dict, state: tuple) -> Schedule:
    schedule: Schedule = [None] * len(problem.shifts)
    while state in parent:
        prev, w = parent[state]
        schedule[order[prev[0]]] = w
        state = prev
    return schedule
