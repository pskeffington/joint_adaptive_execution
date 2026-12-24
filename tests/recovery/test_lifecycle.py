import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from tests.support import ROOT, SIMULATION, Simulation, quiet_runtime, simulation_config

HARD_MIX = {"analyze": 0.45, "implement": 0.35, "transform": 0.02, "explain": 0.03, "verify": 0.15}


class Lifecycle(unittest.TestCase):
    def simulation(self, **options):
        simulation = Simulation(**options)
        self.addCleanup(simulation.close)
        return simulation

    def statuses(self, simulation):
        return {row["version"]: row["status"] for row in simulation.runtime.store.policy_history(50)}

    def promoted(self, **options):
        simulation = self.simulation(**options).run(3000, until="promoted")
        self.assertEqual(simulation.actions()[-1], "promoted")
        return simulation

    def test_promotion_passes_every_stage_and_protects_critical_work(self):
        simulation = self.promoted()
        events = [item["event"] for item in reversed(simulation.runtime.store.policy_events(20))]
        self.assertEqual(events, ["initialized", "shadow_started", "canary_started", "promoted"])
        view = simulation.runtime.registry.view()
        self.assertEqual((view.active.kind, view.active.version), ("contextual", 2))
        self.assertLessEqual(view.active.loss_bound("standard"), 0.02)
        simulation.run(1500)
        critical = [record for record in simulation.results if record["workload_class"] == "critical"]
        self.assertGreater(len(critical), 200)
        self.assertEqual({(record["purpose"], record["arm_id"]) for record in critical}, {("protected", "a4")})
        experimental = sum(record["purpose"] in ("exploration", "canary") for record in simulation.results)
        self.assertLessEqual(experimental / len(simulation.results), 0.1)
        self.assertIn("a4", {record["arm_id"] for record in simulation.results[:300] if record["purpose"] == "policy"})
        self.assertGreater(sum(record["arm_id"] != "a4" for record in simulation.results[-500:]), 250)

    def test_degradation_suspends_quarantines_restores_and_requalifies(self):
        simulation = self.promoted()
        simulation.run(600)
        simulation.runtime.world.skill_shift = {"medium": -0.25}
        changed = simulation.index
        simulation.run(1200, until="degradation_suspected")
        self.assertIn("model:medium", simulation.events[-1]["reason"])
        self.assertLess(simulation.index - changed, 600)
        self.assertEqual(simulation.runtime.controller.plan.exploration_rate, 0.0)
        simulation.run(1200, until="fallback")
        event = simulation.events[-1]
        self.assertEqual((event["degraded"], self.statuses(simulation)[2]), ("medium", "quarantined"))
        self.assertGreaterEqual(event["groups"], 200)
        self.assertEqual(simulation.runtime.registry.view().active.kind, "fixed")
        self.assertEqual(simulation.runtime.controller.plan.exploration_rate, 0.0)
        simulation.run(6000, until="promoted")
        self.assertEqual(simulation.actions()[-1], "promoted")
        version = simulation.events[-1]["version"]
        self.assertGreater(version, event["version"])
        self.assertEqual(self.statuses(simulation)[2], "quarantined")
        self.assertGreater(simulation.runtime.registry.body(version)["training"]["seq"], simulation.runtime.controller.state["change_point"])

    def test_default_is_not_trusted_after_its_own_model_degrades(self):
        simulation = self.simulation(verified=False).run(900)
        simulation.runtime.world.skill_shift = {"large": -0.35}
        simulation.run(2500, until="fallback")
        event = simulation.events[-1]
        self.assertEqual((event["action"], event["degraded"], event["arm"] != "a4"), ("fallback", "large", True))
        self.assertGreater(event["fallback_quality"], event["previous_reference_quality"])
        simulation.run(300)
        self.assertEqual({record["arm_id"] for record in simulation.results[-300:] if record["workload_class"] == "critical"}, {event["arm"]})

    def test_workload_shift_requalifies_without_blaming_a_model(self):
        simulation = self.promoted()
        simulation.run(800)
        before = len(simulation.events)
        simulation.run(1500, weights=HARD_MIX)
        self.assertEqual([(event["action"], event.get("degraded", "")) for event in simulation.events[before:before + 2]], [("degradation_suspected", ""), ("degradation_cleared", "")])
        self.assertEqual(simulation.runtime.registry.view().active.version, 2)

    def test_latency_regression_is_detected(self):
        simulation = self.promoted()
        simulation.run(600)
        simulation.runtime.world.latency_factor = {"medium": 2.5}
        simulation.run(2500, until="fallback")
        self.assertEqual((simulation.actions()[-1], simulation.events[-1]["degraded"]), ("fallback", "medium"))
        self.assertTrue(any("latency:medium" in str(event.get("reason")) for event in simulation.events))

    def test_lost_feedback_stops_experiments_and_retires_the_learned_policy(self):
        simulation = self.promoted()
        simulation.verified, simulation.review_delay = False, None
        simulation.runtime.engine.review_sink = simulation._submit
        start = simulation.index
        simulation.run(2500, until="fallback")
        self.assertEqual(simulation.events[-1]["reason"], "evidence_unavailable")
        self.assertLessEqual(simulation.index - start, 1200)
        self.assertTrue(simulation.runtime.controller.stale)
        simulation.run(200)
        self.assertEqual({record["purpose"] for record in simulation.results[-200:]}, {"policy", "protected"})
        self.assertEqual({record["arm_id"] for record in simulation.results[-200:]}, {"a4"})

    def test_delayed_feedback_suspends_exploration_until_it_catches_up(self):
        simulation = self.simulation(verified=False).run(700)
        self.assertGreater(simulation.runtime.controller.plan.exploration_rate, 0.0)
        simulation.review_delay = 400
        simulation.run(500)
        self.assertTrue(simulation.runtime.controller.stale)
        self.assertEqual(simulation.runtime.controller.plan.exploration_rate, 0.0)
        simulation.review_delay = 10
        simulation.run(900)
        self.assertFalse(simulation.runtime.controller.stale)
        self.assertGreater(simulation.runtime.controller.plan.exploration_rate, 0.0)


class Persistence(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "harness.sqlite")

    def test_restart_resumes_the_same_decisions(self):
        def trace(simulation):
            keys = ("ordinal", "stage", "purpose", "arm_id", "propensity", "quality_balance", "policy_version", "candidate_version")
            return [tuple(record[key] for key in keys) for record in simulation.results], [(event["at"], event["action"], event.get("version")) for event in simulation.events]

        whole = Simulation(seed=901)
        self.addCleanup(whole.close)
        whole.run(2600)
        first = Simulation(seed=901, db=self.path)
        while first.index < 1300 or first.runtime.controller.inbox:
            first.run(1)
        records, events = trace(first)
        first.close()
        second = Simulation(seed=901, db=self.path, offline=0)
        second.index = first.index
        second.run(2600 - first.index)
        self.addCleanup(second.close)
        later_records, later_events = trace(second)
        self.assertEqual((records + later_records, events + later_events), trace(whole))
        self.assertIn("promoted", whole.actions())

    def test_kill_during_writes_keeps_a_verifiable_log_and_continues(self):
        command = [sys.executable, "-m", "adaptive_harness", "--config", str(ROOT / "config" / "simulation.json"), "--db", self.path, "--quiet", "demo", "--tasks", "100000"]
        process = subprocess.Popen(command, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, stdout=subprocess.DEVNULL)
        limit, count = time.monotonic() + 60, 0
        while count < 3500 and time.monotonic() < limit:
            time.sleep(0.1)
            try:
                with sqlite3.connect(self.path) as connection:
                    count = connection.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]
            except sqlite3.OperationalError:
                continue
        process.send_signal(signal.SIGKILL)
        process.wait()
        self.assertGreaterEqual(count, 3500)
        simulation = Simulation(db=self.path, offline=0)
        self.addCleanup(simulation.close)
        store, ordinal = simulation.runtime.store, simulation.runtime.engine.ordinal
        self.assertTrue(store.verify_chain()["valid"])
        self.assertGreater(simulation.runtime.controller.position, 3000)
        simulation.index = 500_000
        simulation.run(150)
        self.assertEqual([record["ordinal"] for record in simulation.results], list(range(ordinal + 1, ordinal + 151)))
        self.assertTrue(store.verify_chain()["valid"])

    def _tamper(self, statement):
        with sqlite3.connect(self.path) as connection:
            connection.execute(statement)

    def test_tampering_is_detected_and_a_corrupt_policy_is_not_served(self):
        simulation = Simulation(db=self.path).run(3000, until="promoted")
        simulation.close()
        self._tamper("UPDATE policies SET body_json = replace(body_json, '\"quality_weight\":', '\"quality_weight\":1') WHERE status = 'active'")
        runtime = quiet_runtime(simulation_config(), db_path=self.path)
        self.assertEqual((runtime.registry.view().active.kind, runtime.registry.view().active.reference_arm), ("fixed", "a4"))
        self.assertEqual({row["version"]: row["status"] for row in runtime.store.policy_history(10)}[2], "incompatible")
        self.assertTrue(runtime.store.verify_chain()["valid"])
        runtime.close()
        self._tamper("UPDATE experiences SET quality = 1.0, reward = 1.0 WHERE seq = (SELECT MIN(seq) FROM experiences WHERE quality = 0.0)")
        runtime = quiet_runtime(simulation_config(), db_path=self.path)
        self.addCleanup(runtime.close)
        self.assertFalse(runtime.store.verify_chain()["valid"])

    def test_changed_strategies_invalidate_learned_state(self):
        simulation = Simulation(db=self.path).run(3000, until="promoted")
        simulation.close()
        arms = [dict(arm) for arm in SIMULATION["arms"]]
        arms[2]["max_output_tokens"] = 900
        runtime = quiet_runtime(simulation_config(arms=arms), db_path=self.path)
        self.addCleanup(runtime.close)
        self.assertEqual(runtime.registry.view().active.kind, "fixed")
        self.assertIsNone(runtime.controller.state["examination"])
        self.assertNotIn("a2", {arm for group in runtime.controller.groups.values() for arm in group.items})


if __name__ == "__main__":
    unittest.main()
