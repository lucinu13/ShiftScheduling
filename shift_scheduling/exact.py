"""Exact reference solution as a Mixed-Integer Linear Program (optional).

Not one of the AI techniques being compared: it is used only to know the true
optimum of the instance, so the other methods can be reported as a gap to it.
Requires SciPy >= 1.9 (uses the HiGHS solver through ``scipy.optimize.milp``).

    x[s,w] in {0,1}   worker w covers shift s (only for statically eligible pairs)
    u[s]   in {0,1}   shift s is left uncovered
    d[w]   >= 0       hours worker w is below their minimum

    minimise   UNCOVERED_COST * sum(u) + DEFICIT_COST * sum(d)
    subject to sum_w x[s,w] + u[s] = 1               for every shift
               sum_{s on day t} x[s,w] <= 1          for every worker and day
               sum_s hours[s] * x[s,w] <= max[w]     for every worker
               sum_s hours[s] * x[s,w] + d[w] >= min[w]
"""
from __future__ import annotations

from .problem import DEFICIT_COST, UNCOVERED_COST, Problem, Schedule


def exact_schedule(problem: Problem) -> Schedule:
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The exact solver needs SciPy: pip install scipy") from exc

    shifts, workers = problem.shifts, problem.workers
    pairs = [(s, w) for s in range(len(shifts)) for w in problem.candidates[s]]
    nx, ns, nw = len(pairs), len(shifts), len(workers)
    n = nx + ns + nw
    u0, d0 = nx, nx + ns

    cost = np.zeros(n)
    cost[u0:d0] = UNCOVERED_COST
    cost[d0:] = DEFICIT_COST

    n_rows = ns + nw * 7 + nw * 2
    a = lil_matrix((n_rows, n))
    lo, hi = np.empty(n_rows), np.empty(n_rows)
    for i, (s, w) in enumerate(pairs):
        a[s, i] = 1                                   # cover each shift once
        a[ns + w * 7 + shifts[s].day, i] = 1          # one shift per day
        a[ns + nw * 7 + w, i] = shifts[s].hours       # max hours
        a[ns + nw * 8 + w, i] = shifts[s].hours       # min hours (with deficit)
    for s in range(ns):
        a[s, u0 + s] = 1
        lo[s] = hi[s] = 1
    lo[ns:ns + nw * 7], hi[ns:ns + nw * 7] = 0, 1
    for w, worker in enumerate(workers):
        lo[ns + nw * 7 + w], hi[ns + nw * 7 + w] = -np.inf, worker.max_hours
        a[ns + nw * 8 + w, d0 + w] = 1
        lo[ns + nw * 8 + w], hi[ns + nw * 8 + w] = worker.min_hours, np.inf

    integrality = np.r_[np.ones(nx + ns), np.zeros(nw)]
    upper = np.r_[np.ones(nx + ns), np.full(nw, np.inf)]
    res = milp(cost, constraints=LinearConstraint(a.tocsr(), lo, hi),
               integrality=integrality, bounds=Bounds(0, upper))
    if not res.success:
        raise RuntimeError(f"MILP solver failed: {res.message}")

    schedule: Schedule = [None] * ns
    for i, (s, w) in enumerate(pairs):
        if res.x[i] > 0.5:
            schedule[s] = w
    return schedule
