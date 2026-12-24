import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass

from . import __version__
from .canonical import parse_strict
from .schema import SchemaError, check_schema

MODERN_VERSIONS = ("2026-07-28",)
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
UNSUPPORTED_PROTOCOL_VERSION = -32022
METHOD_NOT_FOUND = -32601
META_PREFIX = "io.modelcontextprotocol/"
CLIENT_INFO = {"name": "adaptive-harness", "version": __version__}
BASE_ENVIRONMENT = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")
MAX_MESSAGE_BYTES = 1024 * 1024
MAX_RESULT_CHARS = 32_000
MAX_LIST_PAGES = 10
PROBE_TIMEOUT_S = 3.0
CONNECTION_CLOSED = "server closed the connection"


class McpError(Exception):
    def __init__(self, message: str, code: int | None = None, data=None):
        super().__init__(message)
        self.code = code
        self.data = data


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool


class McpStdioClient:
    def __init__(self, name, command, allowed_tools, evaluator, idempotent_tools=(), env_passthrough=(), timeout_s: float = 10.0):
        self.name = name
        self.command = list(command)
        self.allowed = frozenset(allowed_tools)
        self.idempotent = frozenset(idempotent_tools)
        self.evaluator = evaluator
        self.environment = {key: os.environ[key] for key in (*BASE_ENVIRONMENT, *env_passthrough) if key in os.environ}
        self.timeout_s = timeout_s
        self.process = None
        self.call_lock = threading.RLock()
        self.request_id = 0
        self.modern = False
        self.disconnected = True
        self.protocol_version = None
        self.tools = {}
        self.excluded = {}

    def start(self) -> "McpStdioClient":
        with self.call_lock:
            self._spawn()
            try:
                self._negotiate()
                self._list_tools()
            except McpError:
                self.close()
                raise
            return self

    def _spawn(self) -> None:
        self.close()
        self.messages, self.disconnected = queue.Queue(maxsize=1024), False
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=self.environment)
        threading.Thread(target=self._read, args=(self.process.stdout, self.messages), name=f"mcp-{self.name}", daemon=True).start()

    @staticmethod
    def _read(stream, messages) -> None:
        while True:
            line = stream.readline(MAX_MESSAGE_BYTES + 1)
            if not line:
                messages.put(None)
                return
            if len(line) > MAX_MESSAGE_BYTES:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_MESSAGE_BYTES)
                continue
            try:
                message = parse_strict(line)
            except ValueError:
                continue
            if isinstance(message, dict):
                messages.put(message)

    def _send(self, message) -> None:
        try:
            self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except (OSError, ValueError):
            self.disconnected = True
            raise McpError(CONNECTION_CLOSED) from None

    def _request(self, method: str, params: dict, timeout_s: float | None = None) -> dict:
        if self.modern:
            params = {**params, "_meta": {
                f"{META_PREFIX}protocolVersion": self.protocol_version,
                f"{META_PREFIX}clientInfo": CLIENT_INFO,
                f"{META_PREFIX}clientCapabilities": {},
            }}
        self.request_id += 1
        request_id = self.request_id
        self._send({"id": request_id, "method": method, "params": params})
        limit = time.monotonic() + (timeout_s or self.timeout_s)
        while True:
            try:
                message = self.messages.get(timeout=max(0.0, limit - time.monotonic()))
            except queue.Empty:
                self._send({"method": "notifications/cancelled", "params": {"requestId": request_id, "reason": "timeout"}})
                raise McpError(f"{method} timed out") from None
            if message is None:
                self.disconnected = True
                raise McpError(CONNECTION_CLOSED)
            if "method" in message:
                self._answer(message)
                continue
            if message.get("id") != request_id:
                continue
            error = message.get("error")
            if error is not None:
                error = error if isinstance(error, dict) else {}
                raise McpError(f"{method} failed: {str(error.get('message', ''))[:200]}", error.get("code"), error.get("data"))
            result = message.get("result")
            if not isinstance(result, dict):
                raise McpError(f"{method} returned a malformed result")
            if result.get("resultType", "complete") != "complete":
                raise McpError(f"{method} requires interactive input that this client does not provide")
            return result

    def _answer(self, message) -> None:
        if self.modern or "id" not in message:
            return
        if message["method"] == "ping":
            self._send({"id": message["id"], "result": {}})
        else:
            self._send({"id": message["id"], "error": {"code": METHOD_NOT_FOUND, "message": "method not supported by client"}})

    def _negotiate(self) -> None:
        self.modern, self.protocol_version = True, MODERN_VERSIONS[0]
        try:
            offered = self._request("server/discover", {}, min(self.timeout_s, PROBE_TIMEOUT_S)).get("supportedVersions")
        except McpError as error:
            if error.code != UNSUPPORTED_PROTOCOL_VERSION:
                self._initialize(respawn=str(error) == CONNECTION_CLOSED)
                return
            offered = error.data.get("supported") if isinstance(error.data, dict) else None
        mutual = [version for version in MODERN_VERSIONS if isinstance(offered, list) and version in offered]
        if not mutual:
            raise McpError(f"no mutually supported protocol version in {str(offered)[:200]}")
        self.protocol_version = mutual[0]

    def _initialize(self, respawn: bool) -> None:
        self.modern = False
        if respawn:
            self._spawn()
        result = self._request("initialize", {"protocolVersion": LEGACY_VERSIONS[0], "capabilities": {}, "clientInfo": CLIENT_INFO})
        self.protocol_version = result.get("protocolVersion")
        if self.protocol_version not in LEGACY_VERSIONS:
            raise McpError(f"server selected unsupported protocol version {str(self.protocol_version)[:40]!r}")
        self._send({"method": "notifications/initialized"})

    def _list_tools(self) -> None:
        self.tools, self.excluded, cursor = {}, {}, None
        for _ in range(MAX_LIST_PAGES):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            for tool in result.get("tools") or ():
                name = tool.get("name") if isinstance(tool, dict) else None
                if name not in self.allowed:
                    continue
                try:
                    check_schema(tool.get("inputSchema"))
                    if "outputSchema" in tool:
                        check_schema(tool["outputSchema"])
                    self.tools[name] = tool
                except SchemaError as error:
                    self.excluded[name] = str(error)[:200]
            cursor = result.get("nextCursor")
            if not cursor:
                return

    def call_tool(self, name: str, arguments) -> ToolResult:
        if name not in self.allowed:
            raise McpError(f"tool {name[:64]} is not allowlisted")
        with self.call_lock:
            if self.disconnected or self.process is None or self.process.poll() is not None:
                self.start()
            if name not in self.tools:
                raise McpError(f"tool {name} is unavailable: {self.excluded.get(name, 'not offered by the server')}")
            tool = self.tools[name]
            violations = self.evaluator.violations(tool["inputSchema"], arguments)
            if violations:
                raise McpError(f"arguments rejected: {violations[0][:300]}")
            result = self._request("tools/call", {"name": name, "arguments": arguments})
        is_error, structured = bool(result.get("isError")), result.get("structuredContent")
        if "outputSchema" in tool and not is_error and self.evaluator.violations(tool["outputSchema"], structured):
            raise McpError("structured content violated the declared output schema")
        parts = [str(item.get("text", "")) for item in result.get("content") or () if isinstance(item, dict) and item.get("type") == "text"]
        if not parts and structured is not None:
            parts = [json.dumps(structured, ensure_ascii=False)]
        return ToolResult("\n".join(parts)[:MAX_RESULT_CHARS], is_error)

    def definition(self, name: str) -> dict:
        tool = self.tools[name]
        return {"type": "function", "function": {"name": name, "description": str(tool.get("description", ""))[:1024], "parameters": tool["inputSchema"]}}

    def close(self) -> None:
        with self.call_lock:
            process, self.process = self.process, None
            if process is None:
                return
            for action in (process.stdin.close, process.terminate, process.kill):
                try:
                    action()
                    process.wait(timeout=2)
                    break
                except (OSError, subprocess.TimeoutExpired):
                    continue
            process.stdout.close()
