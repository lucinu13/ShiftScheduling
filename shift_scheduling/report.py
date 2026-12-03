"""Printing and exporting schedules."""
from __future__ import annotations

import csv
from pathlib import Path

from .problem import DAY_NAMES, Metrics, Problem, Schedule


def format_schedule(problem: Problem, schedule: Schedule) -> str:
    lines = []
    order = sorted(range(len(problem.shifts)),
                   key=lambda s: (problem.shifts[s].day,
                                  problem.shifts[s].slot != "morning",
                                  problem.shifts[s].role, s))
    current_day = None
    for s in order:
        shift = problem.shifts[s]
        if shift.day != current_day:
            current_day = shift.day
            lines.append(f"\n{DAY_NAMES[shift.day]}")
        w = schedule[s]
        who = problem.workers[w].name if w is not None else "-- UNCOVERED --"
        lines.append(f"  {shift.slot:<9} | {shift.role:<10} | {shift.hours} h -> {who}")
    return "\n".join(lines)


def format_hours(problem: Problem, metrics: Metrics) -> str:
    lines = [f"{'Worker':<8}{'Hours':>6}{'Min':>6}{'Max':>6}  Status"]
    for worker, h in zip(problem.workers, metrics.hours):
        if h < worker.min_hours:
            status = f"{worker.min_hours - h} h below minimum"
        elif h > worker.max_hours:
            status = f"{h - worker.max_hours} h above maximum"
        else:
            status = "ok"
        lines.append(f"{worker.name:<8}{h:>6}{worker.min_hours:>6}{worker.max_hours:>6}  {status}")
    return "\n".join(lines)


def save_schedule_csv(problem: Problem, schedule: Schedule, path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["day", "day_name", "shift_name", "role", "hours", "worker"])
        for s, shift in enumerate(problem.shifts):
            w = schedule[s]
            writer.writerow([shift.day, DAY_NAMES[shift.day], shift.slot, shift.role,
                             shift.hours, problem.workers[w].name if w is not None else ""])
