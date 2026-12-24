import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace

from tests.support import StubModelServer, completion, endpoint_config, quiet_runtime, self_signed

from adaptive_harness.adapters import CircuitBreaker, InferenceError, InferenceRequest, OpenAICompatibleAdapter
from adaptive_harness.config import load_config
from adaptive_harness.task import Task


def request(**changes):
    values = {"task_id": "t", "attempt_index": 0, "arm": SimpleNamespace(temperature=0.0), "messages": ({"role": "user", "content": "hello"},), "max_output_tokens": 16}
    return InferenceRequest(**{**values, **changes})


class AdapterCase(unittest.TestCase):
    def adapter(self, responder, model=None, certificate=None, sleep=lambda seconds: None):
        self.stub = StubModelServer(responder, certificate)
        self.addCleanup(self.stub.close)
        adapter = OpenAICompatibleAdapter(endpoint_config(self.stub.url, model).models["primary"], sleep=sleep)
        self.addCleanup(adapter.close)
        return adapter

    def failure(self, adapter, **changes):
        with self.assertRaises(InferenceError) as caught:
            adapter.complete(request(**changes))
        return caught.exception


class Transport(AdapterCase):
    def test_success_reuses_the_connection_and_reports_provider_usage(self):
        adapter = self.adapter(lambda index, body: completion("ok"))
        for _ in range(3):
            result = adapter.complete(request())
        self.assertEqual((result.text, result.tokens_in, result.tokens_out, result.usage_basis), ("ok", 12, 5, "provider"))
        self.assertEqual((self.stub.connections, self.stub.requests[0]["path"]), (1, "/v1/chat/completions"))

    def test_transient_failures_are_retried_and_retry_after_is_honoured(self):
        delays = []
        adapter = self.adapter(lambda index, body: (429, {}, {"Retry-After": "3"}) if index == 0 else completion("ok"), sleep=delays.append)
        self.assertEqual(adapter.complete(request()).text, "ok")
        self.assertEqual(len(delays), 1)
        self.assertGreaterEqual(delays[0], 3.0)

    def test_retry_limit_and_permanent_errors(self):
        adapter = self.adapter(lambda index, body: (503, {}, {}))
        self.assertEqual(self.failure(adapter).error_class, "http_5xx")
        self.assertEqual(len(self.stub.requests), 2)
        adapter = self.adapter(lambda index, body: (400, {}, {}))
        self.assertEqual(self.failure(adapter).error_class, "http_4xx")
        self.assertEqual(len(self.stub.requests), 1)

    def test_deadline_bounds_a_slow_endpoint(self):
        adapter = self.adapter(lambda index, body: (time.sleep(2), completion("late"))[1])
        started = time.monotonic()
        self.assertEqual(self.failure(adapter, deadline=time.monotonic() + 0.3).error_class, "timeout")
        self.assertLess(time.monotonic() - started, 1.5)

    def test_stale_connection_is_replaced(self):
        adapter = self.adapter(lambda index, body: completion("ok"))
        adapter.complete(request())
        adapter.local.connection.sock.shutdown(2)
        self.assertEqual(adapter.complete(request()).text, "ok")

    def test_unreachable_endpoint(self):
        adapter = self.adapter(lambda index, body: completion("ok"))
        self.stub.server.server_close()
        adapter.port = 1
        self.assertEqual(self.failure(adapter).error_class, "connection")

    def test_malformed_and_oversized_payloads(self):
        for payload in (b"not json", b'{"choices":[]}', b'{"choices":[{"message":{"content":5}}]}', b'{"choices":[{"message":{"content":"x","tool_calls":[1]}}]}'):
            self.assertEqual(self.failure(self.adapter(lambda index, body, payload=payload: (200, payload, {}))).error_class, "invalid_response")
        self.assertEqual(self.failure(self.adapter(lambda index, body: (200, b" " * (5 * 1024 * 1024), {}))).error_class, "invalid_response")

    def test_tls_requires_a_trusted_certificate(self):
        with tempfile.TemporaryDirectory() as directory:
            certificate = self_signed(directory)
            self.assertEqual(self.failure(self.adapter(lambda index, body: completion("ok"), certificate=certificate)).error_class, "tls_verification")
            adapter = self.adapter(lambda index, body: completion("ok"), {"ca_file": certificate[0]}, certificate)
            self.assertEqual(adapter.complete(request()).text, "ok")

    def test_credentials_come_from_the_environment(self):
        os.environ["AH_TEST_KEY"] = "secret-value"
        self.addCleanup(os.environ.pop, "AH_TEST_KEY")
        self.adapter(lambda index, body: completion("ok"), {"api_key_env": "AH_TEST_KEY"}).complete(request())
        self.assertEqual(self.stub.requests[0]["authorization"], "Bearer secret-value")

    def test_circuit_breaker_opens_and_recovers(self):
        now = [0.0]
        breaker = CircuitBreaker(threshold=2, cooldown_s=10.0, clock=lambda: now[0])
        breaker.record(False)
        self.assertTrue(breaker.allow())
        breaker.record(False)
        self.assertFalse(breaker.allow())
        now[0] = 10.0
        self.assertTrue(breaker.allow())
        breaker.record(True)
        self.assertTrue(breaker.allow())


class QwenProfile(AdapterCase):
    MODEL = {"profile": "qwen", "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

    def test_reasoning_is_removed_and_template_arguments_are_sent(self):
        adapter = self.adapter(lambda index, body: completion("<think>private steps</think>\n\n42"), self.MODEL)
        self.assertEqual(adapter.complete(request()).text, "42")
        self.assertEqual(self.stub.requests[0]["body"]["chat_template_kwargs"], {"enable_thinking": False})

    def test_structured_output_is_requested_and_usage_is_estimated_when_absent(self):
        adapter = self.adapter(lambda index, body: completion('{"a":1}', tokens=None), self.MODEL)
        result = adapter.complete(request(output_schema={"type": "object"}))
        self.assertEqual(result.usage_basis, "estimated")
        self.assertEqual(self.stub.requests[0]["body"]["response_format"]["json_schema"]["schema"], {"type": "object"})

    def test_example_configuration_loads(self):
        from tests.support import ROOT
        config = load_config(ROOT / "config" / "qwen.example.json")
        self.assertTrue(all(model.profile == "qwen" for model in config.models.values()))


class EngineOverHttp(unittest.TestCase):
    def test_failed_check_recovers_on_another_strategy(self):
        stub = StubModelServer(lambda index, body: completion("wrong" if index == 0 else json.dumps({"result": "ANSWER"})))
        self.addCleanup(stub.close)
        runtime = quiet_runtime(endpoint_config(stub.url))
        self.addCleanup(runtime.close)
        result = runtime.engine.execute(Task("t", "Convert the ledger", acceptance={"type": "exact", "expected": "ANSWER"}))
        self.assertEqual((result.status, result.output, [item["arm_id"] for item in result.record["trajectory"]]), ("succeeded", "ANSWER", ["b0", "b1"]))
        self.assertTrue(runtime.store.verify_chain()["valid"])

    def test_unavailable_endpoint_is_reported_not_raised(self):
        runtime = quiet_runtime(endpoint_config("http://127.0.0.1:1/v1", {"max_retries": 0}))
        self.addCleanup(runtime.close)
        result = runtime.engine.execute(Task("t", "Convert the ledger"))
        self.assertEqual((result.status, result.record["error_class"]), ("failed", "connection"))


if __name__ == "__main__":
    unittest.main()
