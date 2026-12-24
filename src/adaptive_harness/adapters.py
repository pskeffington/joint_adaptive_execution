import http.client
import json
import os
import random
import ssl
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from .canonical import parse_strict
from .text import approx_tokens

TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_CONNECTION_AGE_S = 60.0
MAX_BACKOFF_S = 8.0
STALE_CONNECTION = (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)


@dataclass(frozen=True)
class InferenceRequest:
    task_id: str
    attempt_index: int
    arm: object
    messages: tuple
    max_output_tokens: int
    tools: tuple = ()
    output_schema: dict | None = None
    deadline: float | None = None


@dataclass(frozen=True)
class InferenceResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    tool_calls: tuple
    usage_basis: str


class InferenceError(Exception):
    def __init__(self, error_class: str, message: str, latency_ms: float | None = None):
        super().__init__(message)
        self.error_class = error_class
        self.latency_ms = latency_ms


class CircuitBreaker:
    def __init__(self, threshold: int = 5, cooldown_s: float = 30.0, clock=time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.failures = 0
        self.opened_at = None
        self.probing = False
        self.lock = threading.Lock()

    def _wait(self) -> float:
        return 0.0 if self.opened_at is None else max(0.0, self.opened_at + self.cooldown_s - self.clock())

    def allow(self) -> bool:
        with self.lock:
            return self.opened_at is None or (self._wait() <= 0.0 and not self.probing)

    def retry_after(self) -> float:
        with self.lock:
            return self._wait()

    def begin(self) -> bool:
        with self.lock:
            if self.opened_at is None:
                return True
            if self._wait() > 0.0 or self.probing:
                return False
            self.probing = True
            return True

    def record(self, success: bool) -> None:
        with self.lock:
            self.probing = False
            self.failures = 0 if success else self.failures + 1
            if success:
                self.opened_at = None
            elif self.failures >= self.threshold:
                self.opened_at = self.clock()


def strip_reasoning(text: str) -> str:
    head, marker, tail = text.partition("</think>")
    return tail.lstrip() if marker and (head.lstrip().startswith("<think>") or "<think>" not in head) else text


class OpenAICompatibleAdapter:
    def __init__(self, spec, seed: int = 0, sleep=time.sleep, clock=time.monotonic):
        target = urlsplit(spec.base_url)
        self.spec = spec
        self.host = target.hostname
        self.port = target.port
        self.path = target.path.rstrip("/") + "/chat/completions"
        self.context = ssl.create_default_context(cafile=spec.ca_file or None) if target.scheme == "https" else None
        self.sleep = sleep
        self.clock = clock
        self.rng = random.Random(seed)
        self.local = threading.local()
        self.connections = set()
        self.lock = threading.Lock()

    def close(self) -> None:
        with self.lock:
            connections, self.connections = self.connections, set()
        for connection in connections:
            connection.close()

    def _body(self, request) -> bytes:
        body = {
            "model": self.spec.model,
            "messages": list(request.messages),
            "temperature": request.arm.temperature,
            self.spec.max_tokens_field: request.max_output_tokens,
            **self.spec.extra_body,
        }
        if request.tools:
            body["tools"] = list(request.tools)
            body["tool_choice"] = "auto"
        if request.output_schema and "json_schema" in self.spec.capabilities:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": request.output_schema}}
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        key = os.environ.get(self.spec.api_key_env, "") if self.spec.api_key_env else ""
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _close(self) -> None:
        connection = getattr(self.local, "connection", None)
        if connection is not None:
            connection.close()
            self.local.connection = None
            with self.lock:
                self.connections.discard(connection)

    def _connect(self):
        connection = getattr(self.local, "connection", None)
        if connection is not None and self.clock() - self.local.opened_at < MAX_CONNECTION_AGE_S:
            return connection, True
        self._close()
        timeout = self.spec.connect_timeout_s
        if self.context is None:
            connection = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        else:
            connection = http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=self.context)
        connection.connect()
        with self.lock:
            self.connections.add(connection)
        self.local.connection, self.local.opened_at = connection, self.clock()
        return connection, False

    def _remaining(self, limit: float) -> float:
        remaining = limit - self.clock()
        if remaining <= 0.0:
            raise TimeoutError("deadline exceeded")
        return remaining

    def _exchange(self, data, headers, limit):
        while True:
            connection, reused = self._connect()
            try:
                connection.sock.settimeout(self._remaining(limit))
                connection.request("POST", self.path, body=data, headers=headers)
                response = connection.getresponse()
                break
            except STALE_CONNECTION:
                self._close()
                if not reused:
                    raise
        chunks, size = [], 0
        while True:
            if connection.sock is not None:
                connection.sock.settimeout(self._remaining(limit))
            chunk = response.read1(65536)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_RESPONSE_BYTES:
                self._close()
                raise InferenceError("invalid_response", "response exceeded the size limit")
            chunks.append(chunk)
        if response.will_close:
            self._close()
        return response.status, response.headers.get("Retry-After"), b"".join(chunks)

    def _backoff(self, attempt: int, retry_after, limit: float) -> None:
        delay = min(MAX_BACKOFF_S, 0.25 * 2**attempt) * (0.5 + 0.5 * self.rng.random())
        if retry_after and retry_after.isdigit():
            delay = max(delay, min(MAX_BACKOFF_S, float(retry_after)))
        self.sleep(min(delay, self._remaining(limit)))

    def complete(self, request) -> InferenceResult:
        data, headers = self._body(request), self._headers()
        started = self.clock()
        limit = started + self.spec.timeout_s
        if request.deadline is not None:
            limit = min(limit, request.deadline)

        def failure(error_class, message):
            return InferenceError(error_class, message, (self.clock() - started) * 1000.0)

        for attempt in range(self.spec.max_retries + 1):
            final = attempt == self.spec.max_retries
            try:
                status, retry_after, raw = self._exchange(data, headers, limit)
                if status in TRANSIENT_STATUS and not final:
                    self._backoff(attempt, retry_after, limit)
                    continue
            except TimeoutError:
                self._close()
                raise failure("timeout", "request timed out") from None
            except ssl.SSLCertVerificationError:
                self._close()
                raise failure("tls_verification", "endpoint certificate was rejected") from None
            except (OSError, http.client.HTTPException):
                self._close()
                if final:
                    raise failure("connection", "endpoint unreachable") from None
                try:
                    self._backoff(attempt, None, limit)
                except TimeoutError:
                    raise failure("timeout", "deadline exceeded during backoff") from None
                continue
            if status != 200:
                error_class = "rate_limited" if status == 429 else "http_5xx" if status >= 500 else "http_4xx" if status >= 400 else "http_unexpected"
                raise failure(error_class, f"HTTP {status}")
            try:
                return self._parse(parse_strict(raw), request, (self.clock() - started) * 1000.0)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                raise failure("invalid_response", "malformed completion payload") from None

    def _parse(self, payload, request, latency_ms) -> InferenceResult:
        message = payload["choices"][0]["message"]
        text = message.get("content") or ""
        if not isinstance(text, str):
            raise TypeError("content must be text")
        if self.spec.profile == "qwen":
            text = strip_reasoning(text)
        tool_calls = tuple(message.get("tool_calls") or ())
        if not all(isinstance(call, dict) for call in tool_calls):
            raise TypeError("tool calls must be objects")
        usage = payload.get("usage") or {}
        counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        if all(isinstance(count, int) and count >= 0 for count in counts):
            return InferenceResult(text, counts[0], counts[1], latency_ms, tool_calls, "provider")
        estimate = sum(approx_tokens(item.get("content") or "") for item in request.messages)
        return InferenceResult(text, estimate, approx_tokens(text), latency_ms, tool_calls, "estimated")
