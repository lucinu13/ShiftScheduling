"""Run with:  python -m unittest discover tests"""
import unittest
from pathlib import Path

from shift_scheduling.astar import astar_schedule
from shift_scheduling.genetic import GeneticConfig, genetic_schedule
from shift_scheduling.greedy import greedy_schedule
from shift_scheduling.problem import (Problem, Shift, Worker, evaluate,
                                      load_problem, violations)
from shift_scheduling.qlearning import QLearningConfig, q_learning_schedule

DATA = Path(__file__).resolve().parent.parent / "data"


def tiny_problem() -> Problem:
    """Two days, three shifts, three workers. Optimum is known by hand:
    W1 takes both supervisor shifts (16 h = its minimum), W2 the barista shift."""
    workers = (
        Worker("W1", "full", frozenset({0, 1}), 16, 16, frozenset({"supervisor"})),
        Worker("W2", "morning", frozenset({0}), 6, 10, frozenset({"barista"})),
        Worker("W3", "afternoon", frozenset({0, 1}), 0, 10, frozenset({"barista"})),
    )
    shifts = (
        Shift(0, "morning", "supervisor", 8),
        Shift(0, "morning", "barista", 6),
        Shift(1, "afternoon", "supervisor", 8),
    )
    return Problem(workers, shifts)


class TestProblem(unittest.TestCase):
    def test_violations_detected(self):
        p = tiny_problem()
        self.assertEqual(violations(p, [0, 1, 0]), [])
        self.assertTrue(violations(p, [1, 1, 0]))        # W2 has no supervisor skill
        self.assertTrue(violations(p, [0, 0, 0]))        # W1 twice on day 0 + skill
        self.assertTrue(violations(p, [0, 2, 0]))        # W3 does not work mornings

    def test_cost(self):
        p = tiny_problem()
        m = evaluate(p, [0, 1, None])
        self.assertEqual(m.uncovered, 1)
        self.assertEqual(m.deficit_hours, 8)
        self.assertEqual(m.cost, 100 + 10 * 8)


class TestSolversOnTinyProblem(unittest.TestCase):
    def test_all_find_optimum(self):
        p = tiny_problem()
        self.assertEqual(astar_schedule(p).schedule, [0, 1, 0])
        self.assertEqual(evaluate(p, greedy_schedule(p)).cost, 0)
        self.assertEqual(evaluate(p, genetic_schedule(p, GeneticConfig(generations=5))[0]).cost, 0)
        sched, _ = q_learning_schedule(p, QLearningConfig(episodes=200))
        self.assertEqual(evaluate(p, sched).cost, 0)


class TestRealInstance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_problem(DATA / "workers.csv", DATA / "shifts.csv")

    def test_instance_shape(self):
        self.assertEqual(len(self.p.workers), 26)
        self.assertEqual(len(self.p.shifts), 94)
        self.assertEqual(self.p.deficit_lower_bound(), 10)

    def test_solutions_are_valid(self):
        for schedule in (greedy_schedule(self.p),
                         astar_schedule(self.p).schedule,
                         genetic_schedule(self.p, GeneticConfig(generations=20))[0],
                         q_learning_schedule(self.p, QLearningConfig(episodes=100))[0]):
            self.assertEqual(violations(self.p, schedule), [])

    def test_astar_optimal_matches_known_optimum(self):
        result = astar_schedule(self.p)
        self.assertTrue(result.optimal_proof)
        self.assertEqual(evaluate(self.p, result.schedule).cost, 120)

    def test_exact_milp_agrees(self):
        try:
            from shift_scheduling.exact import exact_schedule
            sched = exact_schedule(self.p)
        except ImportError:
            self.skipTest("SciPy not installed")
        self.assertEqual(evaluate(self.p, sched).cost, 120)
        self.assertEqual(violations(self.p, sched), [])


if __name__ == "__main__":
    unittest.main()
