import concurrent.futures
import json
import socket
import threading
import time
import unittest

from tests.support import ApiFixture, StubModelServer, aqc_package, completion, endpoint_config, simulation_config, wait_until

from adaptive_harness.api import create_server
from adaptive_harness.openapi import ROUTES
from adaptive_harness.policy import fixed_body

TASK = {"task": {"task_id": "t-1", "objective": "Convert the ledger", "acceptance": {"type": "exact", "expected": "ANSWER"}}}


class ApiCase(unittest.TestCase):
    def api(self, responder=None, **options):
        if responder:
            stub = StubModelServer(responder)
            self.addCleanup(stub.close)
            options["config"] = endpoint_config(stub.url, **options.pop("changes", {}))
        fixture = ApiFixture(**options)
        self.addCleanup(fixture.close)
        return fixture


class Requests(ApiCase):
    def test_task_feedback_and_evidence_round_trip(self):
        api = self.api(lambda index, body: completion("ANSWER"))
        status, result, _ = api.call("POST", "/v1/tasks", TASK)
        self.assertEqual((status, result["status"], result["output"], result["quality"]), (200, "succeeded", "ANSWER", 1.0))
        identifier = result["provenance"]["experience_id"]
        status, record, _ = api.call("GET", f"/v1/experiences/{identifier}")
        self.assertEqual((status, record["experience_id"], record["workload_class"]), (200, identifier, "standard"))
        self.assertNotIn("ANSWER", json.dumps(record))
        rating = {"experience_id": identifier, "source": "independent-review", "value": 1}
        self.assertEqual(api.call("POST", "/v1/feedback", rating)[0], 202)
        self.assertEqual(api.call("POST", "/v1/feedback", rating)[1]["error"]["code"], "duplicate_feedback")
        self.assertEqual(api.call("POST", "/v1/feedback", {**rating, "source": "stranger"})[1]["error"]["code"], "unknown_source")

    def test_contract_violations_are_structured(self):
        api = self.api(lambda index, body: completion("ANSWER"))
        cases = (({"task": {"task_id": "x"}}, "invalid_task"), ({}, "invalid_request"), ({**TASK, "aqc": {}}, "invalid_request"), ({**TASK, "extra": 1}, "invalid_request"),
                 ({"task": {**TASK["task"], "required_capabilities": ["vision"]}}, "no_eligible_arm"))
        for body, code in cases:
            status, payload, _ = api.call("POST", "/v1/tasks", body)
            self.assertEqual((status, payload["error"]["code"]), (422, code))
        for data in (b"{", b'{"task":1,"task":2}', b"[]", b'{"task":{"task_id":"a","objective":"\\ud800"}}'):
            self.assertEqual(api.call("POST", "/v1/tasks", data)[1]["error"]["code"], "invalid_json")
        self.assertEqual(api.call("POST", "/v1/tasks")[1]["error"]["code"], "invalid_json")
        self.assertEqual(api.call("POST", "/v1/tasks", b"{}", headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual((api.call("GET", "/nope")[0], api.call("DELETE", "/v1/tasks")[0]), (404, 405))

    def test_aqc_task_runs_only_with_matching_authorization(self):
        api, package = self.api(lambda index, body: completion('{"summary":"ok"}')), aqc_package()
        spec = {"package": package, "task_id": "task-001", "authorization": {"reference": "approval/1", "package_sha256": package["integrity"]["package_sha256"]}}
        status, result, _ = api.call("POST", "/v1/tasks", {"aqc": spec})
        self.assertEqual((status, result["status"], result["quality_signal"]), (200, "succeeded", "structural"))
        spec["authorization"]["package_sha256"] = "0" * 64
        self.assertEqual(api.call("POST", "/v1/tasks", {"aqc": spec})[1]["error"]["code"], "invalid_task")

    def test_review_queue_hides_the_strategy_and_clears_after_review(self):
        api = self.api(lambda index, body: completion("free text"), changes={"feedback__review_queue": True})
        result = api.call("POST", "/v1/tasks", {"task": {"task_id": "t", "objective": "Explain the ledger"}})[1]
        self.assertEqual(api.call("GET", "/v1/reviews")[0], 401)
        reviews = api.call("GET", "/v1/reviews", token="operator-secret")[1]["reviews"]
        self.assertEqual([set(item) for item in reviews], [{"experience_id", "task_id", "objective", "output", "created_at"}])
        api.call("POST", "/v1/feedback", {"experience_id": result["provenance"]["experience_id"], "source": "independent-review", "value": 1})
        self.assertEqual(api.call("GET", "/v1/reviews", token="operator-secret")[1]["reviews"], [])

    def test_deadline_and_overload(self):
        release = threading.Event()
        api = self.api(lambda index, body: (release.wait(5), completion("ANSWER"))[1], changes={"scheduler__max_concurrency": 1, "scheduler__queue_capacity": 1})
        self.addCleanup(release.set)
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(api.call, "POST", "/v1/tasks", {**TASK, "timeout_s": 0.6}) for _ in range(6)]
            statuses = [future.result()[0] for future in futures]
        self.assertIn(429, statuses)
        self.assertTrue(set(statuses) <= {200, 429, 504}, statuses)


class Connections(ApiCase):
    def test_every_rejection_leaves_the_connection_usable_or_closed(self):
        api = self.api(lambda index, body: completion("ANSWER"), client_token="client-secret")
        body = json.dumps(TASK).encode()
        cases = (("POST", "/v1/tasks", body, {}, 401), ("POST", "/v1/unknown", body, {}, 404), ("PUT", "/v1/tasks", body, {}, 405), ("GET", "/health", body, {}, 200),
                 ("POST", "/v1/tasks", body, {"Authorization": "Bearer client-secret", "Content-Type": "text/plain"}, 415), ("POST", "/v1/policy/fallback", body, {}, 401))
        for method, path, data, headers, expected in cases:
            with self.subTest(path=path, method=method):
                connection = api.connection()
                self.assertEqual(api.call(method, path, data, headers=headers, connection=connection)[0], expected)
                status, result, _ = api.call("POST", "/v1/tasks", TASK, token="client-secret", connection=connection)
                self.assertEqual((status, result["status"]), (200, "succeeded"))
                connection.close()

    def _raw(self, api, data, shutdown=False):
        with socket.create_connection(("127.0.0.1", api.port), timeout=5) as client:
            client.sendall(data)
            if shutdown:
                client.shutdown(socket.SHUT_WR)
            received = b""
            while True:
                chunk = client.recv(65536)
                if not chunk:
                    return received
                received += chunk

    def test_ambiguous_framing_is_refused_and_the_connection_closed(self):
        api = self.api(lambda index, body: completion("ANSWER"), changes={"api__read_timeout_s": 1})
        smuggled = b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n"
        head = b"POST /v1/tasks HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        cases = ((head + b"Content-Length: 99999999\r\n\r\n" + smuggled, b"413"), (head + b"Content-Length: 2\r\nContent-Length: 40\r\n\r\n{}" + smuggled, b"400"), (head + b"Content-Length: +2\r\n\r\n{}" + smuggled, b"400"),
                 (head + b"Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n" + smuggled, b"501"), (head + b"Content-Length: 50\r\n\r\n{}", b"408"))
        for data, status in cases:
            with self.subTest(status=status):
                received = self._raw(api, data)
                self.assertTrue(received.startswith(b"HTTP/1.1 " + status), received[:80])
                self.assertEqual(received.count(b"HTTP/1.1 "), 1)
                self.assertIn(b"Connection: close", received)
        self.assertIn(b"incomplete_body", self._raw(api, head + b"Content-Length: 50\r\n\r\n{}", shutdown=True))

    def test_connection_limit_sheds_load(self):
        api = self.api(lambda index, body: completion("ANSWER"), changes={"api__max_connections": 1})
        held = socket.create_connection(("127.0.0.1", api.port), timeout=5)
        self.assertTrue(wait_until(lambda: api.server.slots._value == 0))
        with socket.create_connection(("127.0.0.1", api.port), timeout=5) as refused:
            self.assertEqual(refused.recv(10), b"")
        held.close()
        self.assertTrue(wait_until(lambda: api.server.slots._value == 1))
        self.assertEqual(api.call("GET", "/health")[0], 200)


class Operations(ApiCase):
    def test_openapi_describes_exactly_the_served_routes(self):
        api = self.api(config=simulation_config())
        status, document, _ = api.call("GET", "/openapi.json")
        described = {(method.upper(), path) for path, methods in document["paths"].items() for method in methods}
        self.assertEqual((status, document["openapi"], described), (200, "3.1.0", set(ROUTES)))
        for method, path in described:
            with self.subTest(path=path):
                self.assertNotEqual(api.call(method, path.replace("{experience_id}", "e1"), token="operator-secret")[1], {"error": {"code": "not_found", "message": "unknown route"}})

    def test_operator_actions_need_the_operator_credential(self):
        api = self.api(config=simulation_config(), client_token="client-secret")
        for path in ("/v1/policy/fallback", "/v1/policy/examinations", "/v1/policy/candidates"):
            self.assertEqual(api.call("POST", path, {"reason": "x"}, token="client-secret")[0], 401)
        disabled = self.api(config=simulation_config(), operator_token="")
        self.assertEqual(disabled.call("POST", "/v1/policy/fallback", {"reason": "x"}, token="")[1]["error"]["code"], "operator_access_disabled")
        self.assertEqual(api.call("POST", "/v1/policy/fallback", {"reason": "maintenance"}, token="operator-secret")[1]["action"], "fallback")
        self.assertEqual(api.call("POST", "/v1/policy/examinations", {"reason": "check"}, token="operator-secret")[1]["action"], "examining")
        state = api.call("GET", "/v1/policy", token="client-secret")[1]
        self.assertEqual((state["shadow"]["mode"], state["live_exploration_rate"]), ("examine", 0.0))

    def test_submitted_policy_enters_the_shadow_stage_only(self):
        api = self.api(config=simulation_config())
        config = api.runtime.config
        body = fixed_body(config, 1, None, "a2", {"kind": "submitted"}, "now")
        self.assertEqual(api.call("POST", "/v1/policy/candidates", {"policy": body, "reason": "trial"}, token="operator-secret")[1], {"version": 2, "stage": "shadow"})
        state = api.call("GET", "/v1/policy")[1]
        self.assertEqual((state["active"]["version"], state["candidate"]["stage"]), (1, "shadow"))
        self.assertEqual(api.call("POST", "/v1/policy/candidates", {"policy": body, "reason": "again"}, token="operator-secret")[0], 409)

    def test_readiness_metrics_and_bind_policy(self):
        api = self.api(config=simulation_config())
        status, ready, _ = api.call("GET", "/ready")
        self.assertEqual((status, set(ready["checks"].values())), (200, {True}))
        self.assertIn("# TYPE ah_api_requests_total counter", api.call("GET", "/metrics")[1])
        with self.assertRaisesRegex(RuntimeError, "AH_API_TOKEN must be set"):
            create_server(api.app, "0.0.0.0", 0)
        api.runtime.worker.stop()
        self.assertEqual(api.call("GET", "/ready")[0], 503)


class ConcurrentService(ApiCase):
    def test_scheduler_shadows_and_background_controller_under_load(self):
        api = self.api(config=simulation_config(learning__interval_experiences=50, scheduler__queue_capacity=4096))
        world, engine = api.runtime.world, api.runtime.engine
        tasks = [world.generate(index) for index in range(600)]
        lock = threading.Lock()

        def send(task):
            body = {key: list(value) if isinstance(value, tuple) else value for key, value in vars(task).items() if value not in (None, (), {})}
            return api.call("POST", "/v1/tasks", {"task": body})

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(send, tasks))
        self.assertEqual({status for status, _, _ in results}, {200})
        self.assertTrue(wait_until(lambda: not api.runtime.scheduler.queue and api.runtime.scheduler.running == 0))
        self.assertTrue(wait_until(lambda: api.runtime.worker.steps >= 5))
        metrics = api.runtime.metrics
        self.assertEqual((api.runtime.worker.failures, metrics.total("ah_shadow_failures_total"), metrics.total("ah_shadow_dropped_total")), (0, 0.0, 0.0))
        self.assertGreater(metrics.total("ah_shadow_runs_total"), 100)
        self.assertEqual(engine.ordinal, 600)
        chain = api.runtime.store.verify_chain()
        self.assertEqual((chain["valid"], chain["records"]), (True, 600 + int(metrics.total("ah_shadow_runs_total"))))
        api.runtime.controller.step()
        with lock:
            self.assertEqual(api.runtime.controller.live, 600)

    def test_shutdown_is_prompt_and_idle_worker_survives(self):
        api = self.api(config=simulation_config())
        started = time.monotonic()
        api.server.shutdown()
        api.runtime.scheduler.shutdown(5)
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue(api.runtime.worker.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
