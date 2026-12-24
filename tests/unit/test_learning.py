import math
import random
import unittest

from tests.support import simulation_config

from adaptive_harness.classes import WorkloadClasses
from adaptive_harness.engine import QualityLedger, ShadowBudget
from adaptive_harness.gate import estimate, look_quantile, regression_margin
from adaptive_harness.linalg import cholesky, solve_factored
from adaptive_harness.monitors import FeedbackMonitor, SequentialDetector, WorkloadMonitor
from adaptive_harness.reward import Objective


class Detectors(unittest.TestCase):
    def _run(self, seed, before, after, change, length):
        rng, detector = random.Random(seed), SequentialDetector(200, 0.02, 11.5)
        for index in range(length):
            detector.add(float(rng.random() < (before if index < change else after)), before)
            if detector.alarmed:
                return index
        return None

    def test_no_false_alarm_on_stationary_streams(self):
        for probability in (0.97, 0.8, 0.5):
            self.assertEqual([self._run(seed, probability, probability, 10**9, 10_000) for seed in range(20)], [None] * 20)

    def test_detects_a_drop_after_it_happens(self):
        for seed in range(20):
            at = self._run(seed, 0.7, 0.45, 1000, 4000)
            self.assertIsNotNone(at)
            self.assertTrue(1000 <= at < 1600, at)

    def test_reference_bias_does_not_raise_an_alarm(self):
        rng, detector = random.Random(3), SequentialDetector(200, 0.02, 11.5)
        for _ in range(10_000):
            detector.add(float(rng.random() < 0.8), 0.9)
        self.assertFalse(detector.alarmed)

    def test_workload_monitor_separates_mix_changes_from_noise(self):
        def feed(monitor, rng, shares, center, count):
            for _ in range(count):
                monitor.add(rng.choices("abc", shares)[0], (rng.gauss(center, 1.0),))
        for seed in range(10):
            rng, monitor = random.Random(seed), WorkloadMonitor(400, 300, 5.0)
            feed(monitor, rng, (5, 3, 2), 0.0, 1500)
            monitor.evaluate()
            self.assertFalse(monitor.alarmed)
            feed(monitor, rng, (2, 3, 5), 0.0, 300)
            monitor.evaluate()
            self.assertTrue(monitor.alarmed)

    def test_feedback_monitor_reports_delay_and_loss(self):
        monitor = FeedbackMonitor(60.0, 0.5)
        for index in range(600):
            monitor.expect(str(index), float(index))
            if index >= 10:
                monitor.receive(str(index - 10), float(index))
        self.assertFalse(monitor.evaluate(600.0))
        for index in range(600, 900):
            monitor.expect(str(index), float(index))
        self.assertTrue(monitor.evaluate(900.0))
        for index in range(590, 900):
            monitor.receive(str(index), 900.0 + index)
        self.assertGreater(monitor.median_lag, 60.0)


class Statistics(unittest.TestCase):
    def test_multiplicity_quantile_and_regression_margin(self):
        self.assertAlmostEqual(look_quantile(0.05, 1), 1.6449, places=3)
        self.assertAlmostEqual(look_quantile(0.05, 4), 2.2414, places=3)
        item = lambda value: type("Item", (), {"latency": value})()
        self.assertAlmostEqual(regression_margin([(item(120.0), item(100.0))] * 3, "latency", 0.1).mean, 10.0)
        self.assertEqual(estimate([1.0]).se, math.inf)

    def test_noninferiority_gate_controls_false_promotion(self):
        rng, z, looks, wrong, trials = random.Random(5), look_quantile(0.05, 4), (300, 600, 1200, 2400), 0, 400
        for _ in range(trials):
            values = []
            for look in looks:
                while len(values) < look:
                    values.append(float(rng.random() < 0.08) - float(rng.random() < 0.10))
                if estimate(values).lower(z) > -0.02:
                    wrong += 1
                    break
        self.assertLessEqual(wrong / trials, 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials))

    def test_linear_solver(self):
        rng = random.Random(1)
        rows = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(20)]
        matrix = [[sum(row[i] * row[j] for row in rows) + (i == j) for j in range(6)] for i in range(6)]
        target = [rng.gauss(0, 1) for _ in range(6)]
        solution = solve_factored(cholesky(matrix), target)
        for i in range(6):
            self.assertAlmostEqual(sum(matrix[i][j] * solution[j] for j in range(6)), target[i], places=9)

    def test_reward_is_zero_without_quality_and_never_exceeds_quality(self):
        objective = Objective.from_config(simulation_config())
        metrics = {"tokens_in": 500, "tokens_out": 100, "latency_ms": 900.0, "cost_usd": 0.001, "tool_calls": 0, "memory_mib_s": None}
        self.assertEqual(objective.reward(0.0, metrics), 0.0)
        self.assertTrue(0.0 < objective.reward(1.0, metrics) < 1.0)


class Budgets(unittest.TestCase):
    def test_ledger_never_spends_more_than_the_permitted_degradation(self):
        rng = random.Random(8)
        ledger, spent = QualityLedger(WorkloadClasses(simulation_config().quality), 500, {}), 0.0
        for count in range(1, 20_001):
            ledger.accrue("standard")
            amount = rng.random()
            if rng.random() < 0.3 and ledger.spend("standard", amount):
                spent += amount
            self.assertLessEqual(spent, 0.02 * count + 1e-9)
            self.assertGreaterEqual(ledger.balances["standard"], -1e-9)
        ledger.accrue("critical")
        self.assertFalse(ledger.spend("critical", 1e-6))

    def test_shadow_budget_is_bounded(self):
        budget = ShadowBudget(1000, 0.5)
        budget.spend(1200)
        self.assertLess(budget.available, 0.0)
        budget.earn(10_000)
        self.assertEqual(budget.available, 1000.0)


if __name__ == "__main__":
    unittest.main()
