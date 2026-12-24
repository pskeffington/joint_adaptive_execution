import json
import math
import os
import random
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from tests.support import ROOT, ApiFixture, Simulation, StubModelServer, completion, endpoint_config, quiet_runtime, simulation_config

from adaptive_harness.adapters import CircuitBreaker
from adaptive_harness.engine import ModelsUnavailable
from adaptive_harness.evidence import Single
from adaptive_harness.gate import certified_loss, log_wealth
from adaptive_harness.monitors import WorkloadMonitor
from adaptive_harness.task import Task

sys.path.insert(0, str(ROOT / "bench"))
import qualification

NEED = math.log(1 / 0.05)


class AffirmativeNoninferiority(unittest.TestCase):
    def test_small_or_uneventful_samples_are_not_proof(self):
        self.assertLess(log_wealth([0.0] * 100, -0.02), NEED)
        self.assertGreater(log_wealth([0.0] * 400, -0.02), NEED)
        self.assertEqual(certified_loss([0.0] * 100, 0.02, 0.05), 1.0)
        self.assertLessEqual(certified_loss([0.0] * 400, 0.02, 0.05), 0.02)

    def test_continuous_monitoring_keeps_the_error_rate(self):
        rng, wrong, trials = random.Random(11), 0, 400
        for _ in range(trials):
            values = [float(rng.random() < 0.08) - float(rng.random() < 0.10) for _ in range(2400)]
            wrong += any(log_wealth(values[:count], -0.02) >= NEED for count in range(100, 2401, 100))
        self.assertLessEqual(wrong / trials, 0.05)

    def test_equivalent_and_better_candidates_can_be_certified(self):
        rng, passed = random.Random(12), 0
        for _ in range(50):
            values = [float(rng.random() < 0.03) - float(rng.random() < 0.03) for _ in range(2400)]
            passed += log_wealth(values, -0.02) >= NEED
        self.assertGreaterEqual(passed, 40)

    def _canary(self, differences):
        simulation = Simulation()
        self.addCleanup(simulation.close)
        simulation.run(3000, until="canary_started")
        controller = simulation.runtime.controller
        view = controller.registry.view()
        template = next(group for group in controller.groups.values() if group.plan == "qualify" and group.workload_class == "standard")
        start, metrics = controller.position, {"tokens_in": 100, "tokens_out": 50, "tool_calls": 0, "memory_mib_s": None}
        for index, difference in enumerate(differences):
            singles = {
                "a2": Single("a2", start + index + 1, True, None, None, {**metrics, "latency_ms": 100.0, "cost_usd": 0.001}, None, 0.5 + difference / 2, 1.0, 0.5 + difference / 2, 1.0),
                "a4": Single("a4", start + index + 1, True, None, None, {**metrics, "latency_ms": 1000.0, "cost_usd": 0.01}, None, 0.5 - difference / 2, 1.0, 0.5 - difference / 2, 1.0),
            }
            controller.groups[f"synthetic-{index}"] = replace(template, seq=start + index + 1, plan="canary", purpose="canary", sentinel=False, delivered_arm="a2", delivered_sequence=(), singles=singles, cache={})
        controller.state["position"] = start + len(differences)
        return controller._judge_canary(view), controller

    def test_canary_without_detected_harm_is_not_promoted(self):
        rng = random.Random(4)
        values = [-1.0] * 12 + [1.0] * 6 + [0.0] * 102
        rng.shuffle(values)
        self.assertLess(log_wealth(values, -0.02, -1.0), math.log(100))
        outcome, controller = self._canary(values)
        self.assertEqual((outcome["action"], outcome["stage"]), ("steady", "canary"))
        self.assertEqual(controller.registry.view().active.kind, "fixed")

    def test_canary_is_rejected_when_noninferiority_stays_unconfirmed(self):
        values = [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 26
        outcome, _ = self._canary(values)
        self.assertEqual((outcome["action"], outcome["reason"]), ("rejected", "noninferiority_unconfirmed"))

    def test_canary_with_affirmative_evidence_is_promoted(self):
        self.assertEqual(self._canary([0.0] * 150)[0]["action"], "promoted")


class CircuitBreaking(unittest.TestCase):
    def test_no_request_is_sent_while_every_model_is_suspended(self):
        stub = StubModelServer(lambda index, body: (500, {}, {}))
        self.addCleanup(stub.close)
        runtime = quiet_runtime(endpoint_config(stub.url, {"max_retries": 0}))
        self.addCleanup(runtime.close)
        for index in range(6):
            try:
                runtime.engine.execute(Task(f"t{index}", "Convert"))
            except ModelsUnavailable:
                break
        sent = len(stub.requests)
        for index in range(5):
            with self.assertRaises(ModelsUnavailable) as caught:
                runtime.engine.execute(Task(f"u{index}", "Convert"))
        self.assertEqual(len(stub.requests), sent)
        self.assertGreater(caught.exception.retry_after_s, 0.0)

    def test_api_reports_unavailability_with_a_retry_time(self):
        stub = StubModelServer(lambda index, body: (500, {}, {}))
        self.addCleanup(stub.close)
        api = ApiFixture(endpoint_config(stub.url, {"max_retries": 0}))
        self.addCleanup(api.close)
        replies = [api.call("POST", "/v1/tasks", {"task": {"task_id": f"t{index}", "objective": "Convert"}}) for index in range(8)]
        status, body, headers = replies[-1]
        self.assertEqual((status, body["error"]["code"]), (503, "models_unavailable"))
        self.assertTrue(1 <= int(headers["Retry-After"]) <= 30)

    def test_recovery_admits_a_single_probe(self):
        now = [0.0]
        breaker = CircuitBreaker(threshold=1, cooldown_s=10.0, clock=lambda: now[0])
        breaker.record(False)
        self.assertEqual((breaker.begin(), breaker.retry_after()), (False, 10.0))
        now[0] = 10.0
        self.assertEqual((breaker.begin(), breaker.begin(), breaker.allow()), (True, False, False))
        breaker.record(False)
        self.assertFalse(breaker.allow())
        now[0] = 20.0
        self.assertTrue(breaker.begin())
        breaker.record(True)
        self.assertTrue(breaker.begin() and breaker.begin())


class DurableController(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "harness.sqlite")

    def test_failed_step_recovers_every_observation(self):
        runtime = quiet_runtime(simulation_config(), background=True)
        self.addCleanup(runtime.close)
        controller, failures = runtime.controller, []
        original = controller._advance

        def unstable():
            if not failures:
                failures.append(1)
                raise RuntimeError("injected")
            return original()

        with mock.patch.object(controller, "_advance", unstable):
            for index in range(120):
                runtime.engine.execute(runtime.world.generate(index))
            limit = threading.Event()
            for _ in range(200):
                if runtime.worker.recoveries and runtime.worker.steps:
                    break
                runtime.worker.notify()
                limit.wait(0.05)
        self.assertEqual((runtime.worker.failures, runtime.worker.recoveries), (1, 1))
        controller.step()
        stored = {record["experience_id"] for record in runtime.store.experiences_since(0, 10_000)}
        self.assertEqual(stored, set(controller.index))

    def test_policy_change_and_controller_state_commit_together(self):
        simulation = Simulation(db=self.path)
        self.addCleanup(simulation.close)
        simulation.run(400)
        runtime, saves = simulation.runtime, []
        original = runtime.store.save_controller_state

        def failing(state):
            if state["examination"] is not None:
                saves.append(1)
                raise RuntimeError("injected")
            original(state)

        before = runtime.store.policy_history(10), runtime.store.policy_events(10)
        with mock.patch.object(runtime.store, "save_controller_state", failing), self.assertRaises(RuntimeError):
            runtime.controller.request_examination("test")
        self.assertEqual((runtime.store.policy_history(10), runtime.store.policy_events(10), len(saves)), (*before, 1))
        runtime.controller.rebuild()
        self.assertIsNone(runtime.controller.state["examination"])
        self.assertEqual(runtime.controller.request_examination("again")["action"], "examining")

    def test_shutdown_persists_pending_observations(self):
        runtime = quiet_runtime(simulation_config(learning__interval_experiences=10_000), db_path=self.path, background=True)
        for index in range(37):
            runtime.engine.execute(runtime.world.generate(index))
        last = runtime.store._one("SELECT MAX(seq) FROM experiences")[0]
        runtime.close()
        self.assertFalse(runtime.worker.thread.is_alive())
        reopened = quiet_runtime(simulation_config(), db_path=self.path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.store.controller_state()["position"], last)

    def test_restart_restores_monitors_and_unprocessed_feedback(self):
        first = Simulation(db=self.path, verified=False)
        first.run(1500)
        first.runtime.controller.step()
        for _, experience_id, value in first.pending:
            first.runtime.feedback.submit(experience_id, "independent-review", value)
        expected = first.runtime.controller
        snapshot = json.loads(json.dumps(expected.store.controller_state()))
        self.assertGreater(len(expected.inbox), 0)
        expected.step()
        after = {name: monitor.snapshot() for name, monitor in expected.monitors.items()}
        expected.store.save_controller_state(snapshot)
        first.close()
        second = Simulation(db=self.path, verified=False, offline=0)
        self.addCleanup(second.close)
        second.clock[0] = 1500.0
        restored = second.runtime.controller
        self.assertEqual({name: monitor.snapshot() for name, monitor in restored.monitors.items()}, after)
        self.assertEqual(restored.state["feedback_position"], restored.store.feedback_position())


class WorkloadStatistics(unittest.TestCase):
    def monitor(self, before, after):
        monitor = WorkloadMonitor(100, 50, 5.0)
        for value in [before] * 100 + [after] * 50:
            monitor.add("a", (value,))
        monitor.evaluate()
        return monitor

    def test_constant_samples_with_different_means_are_a_change(self):
        monitor = self.monitor(0.2, 0.6)
        self.assertTrue(monitor.alarmed)
        self.assertTrue(math.isfinite(monitor.statistic))
        json.dumps(monitor.snapshot(), allow_nan=False)

    def test_identical_constant_samples_are_not(self):
        self.assertFalse(self.monitor(0.3, 0.3).alarmed)
        self.assertFalse(self.monitor(0.1 + 0.2, 0.3).alarmed)


class BenchmarkResumption(unittest.TestCase):
    EXPECTED = {"phase": "tuning", "tasks": 10, "config_sha256": "c", "source_sha256": "s"}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.result = {**self.EXPECTED, "scenario": "x", "seed": 1, "value": 0.25}

    def pending(self, replace=False):
        return [(name, seed) for name, seed, _ in qualification.pending(self.out, [1, 2], ["x"], self.EXPECTED, replace)]

    def test_only_intact_matching_results_are_skipped(self):
        path = self.out / "x-1.json"
        qualification.write_result(path, self.result)
        self.assertEqual(self.pending(), [("x", 2)])
        intact = path.read_text(encoding="utf-8")
        for damaged in (intact[:-20], intact.replace("0.25", "0.75"), intact.replace('"source_sha256": "s"', '"source_sha256": "t"'), intact.replace('"seed": 1', '"seed": 3'), "[]"):
            path.write_text(damaged, encoding="utf-8")
            with self.subTest(damaged=damaged[-40:]), self.assertRaises(qualification.ResultError):
                self.pending()
        self.assertEqual(self.pending(replace=True), [("x", 1), ("x", 2)])
        self.assertFalse(path.exists())
        self.assertEqual(len(list(self.out.glob("*.invalid-*"))), 1)

    def test_interrupted_write_leaves_the_previous_result(self):
        path = self.out / "x-1.json"
        qualification.write_result(path, self.result)
        with mock.patch.object(qualification.os, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
            qualification.write_result(path, {**self.result, "value": 0.5})
        self.assertEqual(qualification.check_result(path, self.EXPECTED)["value"], 0.25)
        self.assertEqual([item.name for item in self.out.iterdir()], ["x-1.json"])


class DegradationWithoutLabels(unittest.TestCase):
    def lost_reviews(self, simulation):
        simulation.verified, simulation.review_delay = False, None
        simulation.runtime.engine.review_sink = simulation._submit

    def detect(self, simulation, limit=2500):
        simulation.runtime.world.skill_shift = {"large": -0.35}
        changed = simulation.index
        simulation.run(limit, until="degradation_suspected")
        self.assertEqual(simulation.actions()[-1:], ["degradation_suspected"])
        self.assertIn("disagreement:", simulation.events[-1]["reason"])
        return simulation.index - changed

    def stage(self, until, extra=0, **options):
        simulation = Simulation(**options)
        self.addCleanup(simulation.close)
        if until:
            simulation.run(3500, until=until)
            self.assertEqual(simulation.actions()[-1], until)
        return simulation.run(extra)

    def test_detection_works_in_every_stage_without_reviews(self):
        cases = {"normal": (None, 600), "qualification": ("shadow_started", 20), "canary": ("canary_started", 20), "after promotion": ("promoted", 20)}
        for name, (until, extra) in cases.items():
            with self.subTest(stage=name):
                offline = 400 if until != "shadow_started" else 280
                simulation = self.stage(until, extra, offline=offline)
                self.lost_reviews(simulation)
                self.assertLess(self.detect(simulation), 2500)

    def test_detection_works_during_requalification(self):
        simulation = self.stage("promoted", 300)
        simulation.runtime.world.skill_shift = {"medium": -0.25}
        simulation.run(3000, until="fallback")
        simulation.run(300)
        self.lost_reviews(simulation)
        simulation.runtime.world.skill_shift = {"medium": -0.25, "large": -0.35}
        changed = simulation.index
        simulation.run(3000, until="degradation_suspected")
        self.assertEqual(simulation.actions()[-1], "degradation_suspected")
        self.assertLess(simulation.index - changed, 3000)

    def test_monitoring_continues_while_a_candidate_is_qualified_and_reviews_stop(self):
        simulation = Simulation(verified=False)
        self.addCleanup(simulation.close)
        simulation.run(1200)
        simulation.review_delay = None
        simulation.run(400)
        self.detect(simulation)
        version = simulation.runtime.registry.view().active.version
        simulation.run(1500, until="degradation_unresolved")
        event = simulation.events[-1]
        self.assertEqual((event["action"], event["cause"]), ("degradation_unresolved", "evidence_unavailable"))
        self.assertIn("disagreement:", event["original_alarms"])
        controller = simulation.runtime.controller
        self.assertEqual((controller.plan.exploration_rate, controller.registry.view().active.version), (0.0, version))
        self.assertIsNotNone(controller.describe()["unresolved"])

    def test_disagreement_is_not_treated_as_a_correctness_verdict(self):
        simulation = Simulation(verified=False)
        self.addCleanup(simulation.close)
        simulation.run(1200)
        simulation.review_delay = None
        simulation.run(400)
        self.detect(simulation)
        simulation.run(1500, until="degradation_unresolved")
        self.assertNotIn("degraded", simulation.events[-1])
        self.assertEqual({row["status"] for row in simulation.runtime.store.policy_history(50)} & {"quarantined"}, set())

    def test_sentinel_sampling_is_independent_budgeted_and_spares_critical_work(self):
        simulation = Simulation()
        self.addCleanup(simulation.close)
        simulation.run(2500)
        records = simulation.runtime.store.experiences_since(0, 100_000)
        delivered = [record for record in records if record["stage"] in ("production", "canary")]
        chosen = [record for record in delivered if record["sentinel"]]
        standard = [record for record in delivered if record["workload_class"] == "standard"]
        self.assertEqual({record["workload_class"] for record in chosen}, {"standard"})
        self.assertAlmostEqual(len(chosen) / len(standard), 0.05, delta=0.015)
        self.assertGreater(len({record["plan"] for record in chosen}), 2)
        engine = simulation.runtime.engine
        engine.sentinel_budget.available = -1.0
        self.assertFalse(any(engine._sentinel(simulation.runtime.controller.plan, "standard", ordinal) for ordinal in range(500)))

    def test_starved_monitoring_suspends_experiments(self):
        simulation = Simulation(simulation_config(monitoring__sentinel_token_capacity=0, monitoring__sentinel_token_accrual=0.0, stages__shadow__token_capacity=0, stages__shadow__token_accrual=0.0, monitoring__coverage_window=200))
        self.addCleanup(simulation.close)
        simulation.run(400)
        controller = simulation.runtime.controller
        self.assertTrue(controller.monitoring_gap)
        self.assertEqual(controller.plan.exploration_rate, 0.0)
        self.assertTrue(controller.describe()["sentinel"]["gap"])

    def test_examination_uses_evidence_gathered_since_the_suspected_change(self):
        simulation = Simulation(verified=False)
        self.addCleanup(simulation.close)
        simulation.run(900)
        simulation.review_delay = 300
        simulation.run(600)
        simulation.runtime.world.skill_shift = {"large": -0.35}
        changed = simulation.index
        simulation.run(2500, until="fallback")
        event = simulation.events[-1]
        self.assertEqual((simulation.actions()[-1], event["degraded"]), ("fallback", "large"))
        self.assertGreaterEqual(event["groups"], 200)
        self.assertGreater(event["groups"], event["elapsed"] - 300)
        self.assertLess(simulation.index - changed, 1100)


if __name__ == "__main__":
    unittest.main()
