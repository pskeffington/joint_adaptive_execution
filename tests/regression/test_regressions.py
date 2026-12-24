import json
import os
import tempfile
import unittest

from tests.support import ApiFixture, Simulation, StubModelServer, completion, endpoint_config

from adaptive_harness.canonical import canonicalize, parse_strict


class Regressions(unittest.TestCase):
    def test_rejected_body_is_not_parsed_as_the_next_request(self):
        stub = StubModelServer(lambda index, body: completion("ok"))
        self.addCleanup(stub.close)
        api = ApiFixture(endpoint_config(stub.url), client_token="client-secret")
        self.addCleanup(api.close)
        connection = api.connection()
        body = json.dumps({"task": {"task_id": "t", "objective": "GET /health HTTP/1.1"}}).encode()
        self.assertEqual(api.call("POST", "/v1/tasks", body, connection=connection)[0], 401)
        self.assertEqual(api.call("GET", "/health", connection=connection)[1]["status"], "ok")
        connection.close()

    def test_restart_with_answered_feedback_does_not_look_overdue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "harness.sqlite")
            first = Simulation(db=path, verified=False).run(800)
            self.assertFalse(first.runtime.controller.stale)
            first.close()
            second = Simulation(db=path, verified=False, offline=0)
            second.index = 800
            second.clock[0] = 800.0
            outcome = second.runtime.controller.step()
            self.assertFalse(second.runtime.controller.stale)
            self.assertNotEqual(outcome["action"], "degradation_suspected")
            second.close()

    def test_rare_failures_do_not_trigger_a_false_degradation(self):
        simulation = Simulation(seed=904).run(3000)
        self.addCleanup(simulation.close)
        self.assertNotIn("degradation_suspected", simulation.actions())

    def test_lone_surrogates_and_unsafe_integers_are_refused_before_use(self):
        for text in ('"\\udc00"', "9007199254740992", "1e999"):
            with self.assertRaises(ValueError):
                parse_strict(text)
        self.assertEqual(canonicalize(parse_strict('{"b":1e21,"a":1e-7}')), '{"a":1e-7,"b":1e+21}')

    def test_exploration_probability_matches_the_logged_propensity(self):
        simulation = Simulation(seed=903).run(300)
        self.addCleanup(simulation.close)
        records = [record for record in simulation.results if record["purpose"] in ("policy", "exploration")]
        explored = [record for record in records if record["purpose"] == "exploration"]
        self.assertTrue(all(record["propensity"] <= 0.1 / 5 + 1e-12 for record in explored))
        for record in records:
            if record["purpose"] == "policy":
                self.assertGreaterEqual(record["propensity"], 0.9 - 1e-12)


if __name__ == "__main__":
    unittest.main()
