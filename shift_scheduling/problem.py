"""Problem definition shared by every solver.

All algorithms in this project read the same data, use the same hard
constraints and are scored with the same objective, so their results can be
compared directly.

Hard constraints (never violated by any solver):
    1. A worker is only assigned on days they are available.
    2. A worker is only assigned to the time slot they are available for
       ("morning", "afternoon" or "full" = both).
    3. A worker is only assigned to roles they are qualified for.
    4. A worker works at most one shift per day.
    5. A worker never exceeds their maximum weekly hours.

Soft objective (minimised):
    cost = UNCOVERED_COST * uncovered_shifts + DEFICIT_COST * deficit_hours

where ``deficit_hours`` is the total number of hours by which workers fall
short of their contractual weekly minimum.
"""
from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

UNCOVERED_COST = 100  # cost of leaving one shift without a worker
DEFICIT_COST = 10     # cost of each hour a worker is below their minimum

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday")

# A schedule assigns each shift (by position) a worker index, or None if the
# shift is left uncovered.
Schedule = list[Optional[int]]


@dataclass(frozen=True)
class Worker:
    name: str
    slot: str               # "morning", "afternoon" or "full"
    days: frozenset[int]    # 0 = Monday ... 6 = Sunday
    min_hours: int
    max_hours: int
    skills: frozenset[str]

    def can_cover(self, shift: "Shift") -> bool:
        """Static eligibility: constraints 1-3 (independent of the schedule)."""
        return (shift.day in self.days
                and (self.slot == "full" or self.slot == shift.slot)
                and shift.role in self.skills)


@dataclass(frozen=True)
class Shift:
    day: int
    slot: str
    role: str
    hours: int


@dataclass(frozen=True)
class Problem:
    workers: tuple[Worker, ...]
    shifts: tuple[Shift, ...]
    # candidates[s] = indices of workers that satisfy constraints 1-3 for shift s
    candidates: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        cands = tuple(
            tuple(w for w, worker in enumerate(self.workers) if worker.can_cover(s))
            for s in self.shifts
        )
        object.__setattr__(self, "candidates", cands)

    @property
    def total_shift_hours(self) -> int:
        return sum(s.hours for s in self.shifts)

    @property
    def total_min_hours(self) -> int:
        return sum(w.min_hours for w in self.workers)

    def deficit_lower_bound(self) -> int:
        """Trivial bound: even if every shift hour went to someone below their
        minimum, the deficit cannot be smaller than (sum of minimums - total
        shift hours). The true optimum can be higher (see ``exact.py``)."""
        return max(0, self.total_min_hours - self.total_shift_hours)

    def reordered(self, order: Sequence[int]) -> "Problem":
        return Problem(self.workers, tuple(self.shifts[i] for i in order))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_problem(workers_csv: str | Path, shifts_csv: str | Path) -> Problem:
    workers = []
    with open(workers_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            workers.append(Worker(
                name=row["name"],
                slot=row["availability_schedule"].strip().lower(),
                days=frozenset(int(d) for d in row["availability_days"].split("|")),
                min_hours=int(row["min_weekly_hours"]),
                max_hours=int(row["max_weekly_hours"]),
                skills=frozenset(s.strip().lower() for s in row["skills"].split("|")),
            ))
    shifts = []
    with open(shifts_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            shifts.append(Shift(
                day=int(row["day"]),
                slot=row["shift_name"].strip().lower(),
                role=row["role"].strip().lower(),
                hours=int(row["hours"]),
            ))
    return Problem(tuple(workers), tuple(shifts))


# --------------------------------------------------------------------------- #
# Shift ordering
# --------------------------------------------------------------------------- #

def shift_order(problem: Problem, strategy: str = "most-constrained") -> list[int]:
    """Order in which constructive solvers (greedy, A*, Q-learning) visit shifts.

    - ``input``: the order of the CSV file.
    - ``most-constrained``: shifts with the fewest eligible workers first
      (ties broken by day). This is the general version of the original
      "weekends first" trick: weekend shifts have the most demand and the
      fewest candidates, so they are filled before the candidates run out.
    """
    idx = list(range(len(problem.shifts)))
    if strategy == "input":
        return idx
    if strategy == "most-constrained":
        return sorted(idx, key=lambda s: (len(problem.candidates[s]),
                                          problem.shifts[s].day, s))
    raise ValueError(f"Unknown ordering strategy: {strategy!r}")


# --------------------------------------------------------------------------- #
# Incremental state used by constructive solvers
# --------------------------------------------------------------------------- #

class PartialAssignment:
    """Hours and working days of each worker while a schedule is being built."""

    __slots__ = ("problem", "hours", "day_mask")

    def __init__(self, problem: Problem):
        self.problem = problem
        self.hours = [0] * len(problem.workers)
        self.day_mask = [0] * len(problem.workers)  # bit d set = works on day d

    def eligible(self, s: int) -> list[int]:
        """Workers that can take shift ``s`` without breaking any hard constraint."""
        shift = self.problem.shifts[s]
        bit = 1 << shift.day
        return [w for w in self.problem.candidates[s]
                if not self.day_mask[w] & bit
                and self.hours[w] + shift.hours <= self.problem.workers[w].max_hours]

    def assign(self, s: int, w: int) -> None:
        shift = self.problem.shifts[s]
        self.hours[w] += shift.hours
        self.day_mask[w] |= 1 << shift.day

    def unassign(self, s: int, w: int) -> None:
        shift = self.problem.shifts[s]
        self.hours[w] -= shift.hours
        self.day_mask[w] &= ~(1 << shift.day)

    def deficit(self) -> int:
        return sum(max(0, wk.min_hours - h)
                   for wk, h in zip(self.problem.workers, self.hours))

    def remaining_min(self, w: int) -> int:
        return max(0, self.problem.workers[w].min_hours - self.hours[w])


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

@dataclass
class Metrics:
    cost: float
    uncovered: int
    deficit_hours: int
    workers_below_min: int
    overtime_hours: int
    hours_variance: float
    hours: list[int]
    n_shifts: int

    @property
    def coverage(self) -> float:
        """Percentage of shifts that have a worker."""
        return 100.0 * (self.n_shifts - self.uncovered) / self.n_shifts if self.n_shifts else 100.0


def worker_hours(problem: Problem, schedule: Schedule) -> list[int]:
    hours = [0] * len(problem.workers)
    for s, w in enumerate(schedule):
        if w is not None:
            hours[w] += problem.shifts[s].hours
    return hours


def evaluate(problem: Problem, schedule: Schedule) -> Metrics:
    if len(schedule) != len(problem.shifts):
        raise ValueError("Schedule length does not match number of shifts")
    hours = worker_hours(problem, schedule)
    uncovered = sum(1 for w in schedule if w is None)
    deficit = below = overtime = 0
    for worker, h in zip(problem.workers, hours):
        if h < worker.min_hours:
            deficit += worker.min_hours - h
            below += 1
        overtime += max(0, h - worker.max_hours)
    return Metrics(
        cost=UNCOVERED_COST * uncovered + DEFICIT_COST * deficit,
        uncovered=uncovered,
        deficit_hours=deficit,
        workers_below_min=below,
        overtime_hours=overtime,
        hours_variance=statistics.pvariance(hours) if hours else 0.0,
        hours=hours,
        n_shifts=len(problem.shifts),
    )


def violations(problem: Problem, schedule: Schedule) -> list[str]:
    """List every hard-constraint violation in ``schedule`` (empty = valid)."""
    errors = []
    hours = [0] * len(problem.workers)
    days: list[set[int]] = [set() for _ in problem.workers]
    for s, w in enumerate(schedule):
        if w is None:
            continue
        shift, worker = problem.shifts[s], problem.workers[w]
        where = f"shift {s} ({DAY_NAMES[shift.day]} {shift.slot} {shift.role})"
        if shift.day not in worker.days:
            errors.append(f"{where}: {worker.name} is not available that day")
        if worker.slot != "full" and worker.slot != shift.slot:
            errors.append(f"{where}: {worker.name} only works {worker.slot}s")
        if shift.role not in worker.skills:
            errors.append(f"{where}: {worker.name} lacks the {shift.role} skill")
        if shift.day in days[w]:
            errors.append(f"{where}: {worker.name} already works that day")
        days[w].add(shift.day)
        hours[w] += shift.hours
    for worker, h in zip(problem.workers, hours):
        if h > worker.max_hours:
            errors.append(f"{worker.name}: {h} h exceeds maximum of {worker.max_hours} h")
    return errors
