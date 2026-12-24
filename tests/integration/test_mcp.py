import json
import os
import sys
import tempfile
import time
import unittest

from tests.support import MCP_SERVER, StubModelServer, completion, endpoint_config, quiet_runtime

from adaptive_harness.engine import NoEligibleArm
from adaptive_harness.mcp import McpError, McpStdioClient
from adaptive_harness.sandbox import Evaluator
from adaptive_harness.task import Task

ALLOWED = ("lookup", "write", "broken")


def tool_call(name, **arguments):
    return [{"id": "call-1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]


class Client(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator()
        self.addCleanup(self.evaluator.close)

    def client(self, mode, timeout_s=5.0, state=""):
        client = McpStdioClient("fixture", [sys.executable, str(MCP_SERVER), mode, state], ALLOWED, self.evaluator, ("lookup",), timeout_s=timeout_s)
        self.addCleanup(client.close)
        return client.start()

    def test_current_and_legacy_negotiation(self):
        for mode, version, modern in (("modern", "2026-07-28", True), ("legacy", "2025-06-18", False), ("legacy-exit", "2025-06-18", False)):
            with self.subTest(mode=mode):
                client = self.client(mode)
                self.assertEqual((client.protocol_version, client.modern), (version, modern))
                self.assertEqual(client.call_tool("lookup", {"key": "a"}).text, "value for a")

    def test_no_mutual_version_is_refused(self):
        with self.assertRaisesRegex(McpError, "no mutually supported protocol version"):
            self.client("future")

    def test_only_allowlisted_tools_with_valid_contracts_are_offered(self):
        client = self.client("modern")
        self.assertEqual(sorted(client.tools), ["lookup", "write"])
        self.assertIn("broken", client.excluded)
        for name in ("hidden", "broken"):
            with self.assertRaises(McpError):
                client.call_tool(name, {})

    def test_arguments_and_results_are_validated(self):
        client = self.client("modern")
        for arguments in ({}, {"key": "x" * 17}, {"key": "a", "extra": 1}, {"key": 5}):
            with self.assertRaisesRegex(McpError, "arguments rejected"):
                client.call_tool("lookup", arguments)
        with self.assertRaisesRegex(McpError, "output schema"):
            client.call_tool("lookup", {"key": "invalid"})

    def test_timeout_then_recovery_and_crash_then_restart(self):
        client = self.client("modern", timeout_s=0.5)
        started = time.monotonic()
        with self.assertRaisesRegex(McpError, "timed out"):
            client.call_tool("lookup", {"key": "slow"})
        self.assertLess(time.monotonic() - started, 2.0)
        client = self.client("modern")
        with self.assertRaisesRegex(McpError, "closed the connection"):
            client.call_tool("lookup", {"key": "crash"})
        self.assertEqual(client.call_tool("lookup", {"key": "b"}).text, "value for b")

    def test_unlisted_environment_is_not_inherited(self):
        os.environ["AH_PRIVATE"] = "secret"
        self.addCleanup(os.environ.pop, "AH_PRIVATE")
        self.assertNotIn("AH_PRIVATE", self.client("modern").environment)


class ToolLoop(unittest.TestCase):
    def runtime(self, responder, capabilities=None):
        self.stub = StubModelServer(responder)
        self.addCleanup(self.stub.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = os.path.join(directory.name, "writes")
        mcp = {"servers": [{"name": "fixture", "command": [sys.executable, str(MCP_SERVER), "modern", self.state], "allowed_tools": ["lookup", "write"], "idempotent_tools": ["lookup"]}],
               "tool_capabilities": capabilities or {"records.read": ["lookup"], "records.write": ["write"]}, "max_tool_calls": 2}
        runtime = quiet_runtime(endpoint_config(self.stub.url, mcp=mcp))
        self.addCleanup(runtime.close)
        return runtime

    def test_tool_result_reaches_the_model_as_untrusted_data_with_provenance(self):
        runtime = self.runtime(lambda index, body: completion("", tool_calls=tool_call("lookup", key="inject")) if index == 0 else completion("done"))
        plan = runtime.controller.plan
        result = runtime.engine.execute(Task("t", "Find the record", required_tools=("records.read",), acceptance={"type": "exact", "expected": "done"}))
        self.assertEqual(result.status, "succeeded")
        message = self.stub.requests[1]["body"]["messages"][-1]
        self.assertEqual((message["role"], set(json.loads(message["content"]))), ("tool", {"untrusted_tool_result", "is_error"}))
        self.assertEqual([tool["function"]["name"] for tool in self.stub.requests[0]["body"]["tools"]], ["lookup"])
        call = result.record["trajectory"][0]["tools"][0]
        self.assertEqual((call["server"], call["tool"], call["is_error"], len(call["result_sha256"])), ("fixture", "lookup", False, 64))
        self.assertIs(runtime.controller.plan, plan)

    def test_model_cannot_call_a_tool_that_the_task_did_not_authorize(self):
        runtime = self.runtime(lambda index, body: completion("", tool_calls=tool_call("write", key="a")) if index == 0 else completion("done"))
        result = runtime.engine.execute(Task("t", "Find the record", required_tools=("records.read",)))
        self.assertTrue(result.record["trajectory"][0]["tools"][0]["is_error"])
        self.assertFalse(os.path.exists(self.state))

    def test_non_idempotent_tool_work_is_never_repeated_or_shadowed(self):
        runtime = self.runtime(lambda index, body: completion("", tool_calls=tool_call("write", key="a")) if index == 0 else completion("wrong"))
        runtime.controller.request_examination("exercise shadow planning")
        result = runtime.engine.execute(Task("t", "Append the record", required_tools=("records.write",), acceptance={"type": "exact", "expected": "right"}))
        self.assertEqual((result.status, len(result.record["trajectory"]), result.shadow_arms), ("failed", 1, ()))
        with open(self.state, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "x")

    def test_tool_budget_stops_a_looping_model(self):
        runtime = self.runtime(lambda index, body: completion("", tool_calls=tool_call("lookup", key="a")))
        result = runtime.engine.execute(Task("t", "Find the record", required_tools=("records.read",)))
        self.assertEqual((result.record["error_class"], result.record["metrics"]["tool_calls"]), ("tool_budget_exceeded", 2))

    def test_tool_choice_moves_away_from_a_failing_tool_without_random_trials(self):
        runtime = self.runtime(lambda index, body: completion("x"), {"records.any": ["lookup", "write"]})
        broker = runtime.engine.broker
        self.assertEqual({tuple(broker.select(("records.any",)).capabilities) for _ in range(20)}, {("lookup",)})
        for _ in range(5):
            runtime.store.add_tool_outcome("records.any", "lookup", False)
        self.assertEqual(tuple(broker.select(("records.any",)).capabilities), ("write",))

    def test_missing_tool_capability_is_an_explicit_error(self):
        runtime = self.runtime(lambda index, body: completion("x"))
        with self.assertRaisesRegex(NoEligibleArm, "no connected MCP tool provides records.delete"):
            runtime.engine.execute(Task("t", "Delete", required_tools=("records.delete",)))


if __name__ == "__main__":
    unittest.main()
