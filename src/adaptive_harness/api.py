import hmac
import ipaddress
import json
import math
import os
import re
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .aqc import AqcImportError, import_task
from .canonical import parse_strict
from .config import load_schema
from .engine import ModelsUnavailable, NoEligibleArm
from .feedback import FeedbackRejected
from .openapi import OPEN, OPERATOR, ROUTES, document
from .policy import PolicyConflict, PolicyRejected
from .scheduler import DeadlineExceeded, Overloaded
from .schema import validate
from .task import Task, TaskValidationError
from .text import approx_tokens

CLIENT_TOKEN = "AH_API_TOKEN"
OPERATOR_TOKEN = "AH_OPERATOR_TOKEN"
LENGTH_RE = re.compile(r"[0-9]{1,12}\Z")
EXPERIENCE_ROUTE = re.compile(r"/v1/experiences/([A-Za-z0-9]{1,64})\Z")
REVIEW_PAGE = 50
RESULT_GRACE_S = 1.0


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers=None, close: bool = False):
        super().__init__(message)
        self.status, self.code, self.headers, self.close = status, code, headers or {}, close


def _matches(header: str, token: str) -> bool:
    return bool(token) and hmac.compare_digest(header.encode("utf-8"), f"Bearer {token}".encode("utf-8"))


class HarnessApp:
    def __init__(self, runtime, client_token=None, operator_token=None):
        self.runtime = runtime
        self.client_token = os.environ.get(CLIENT_TOKEN, "") if client_token is None else client_token
        self.operator_token = os.environ.get(OPERATOR_TOKEN, "") if operator_token is None else operator_token
        self.document = document()

    def authorize(self, access: str, header: str) -> None:
        if access == OPEN:
            return
        operator = _matches(header, self.operator_token)
        if access == OPERATOR:
            if not self.operator_token:
                raise ApiError(403, "operator_access_disabled", f"{OPERATOR_TOKEN} is not configured")
            if not operator:
                raise ApiError(401, "unauthorized", "operator credential required", {"WWW-Authenticate": "Bearer"})
        elif self.client_token and not operator and not _matches(header, self.client_token):
            raise ApiError(401, "unauthorized", "missing or invalid bearer token", {"WWW-Authenticate": "Bearer"})

    def _checked(self, name: str, body: dict) -> dict:
        violations = validate(load_schema(name), body)
        if violations:
            raise ApiError(422, "invalid_request", "; ".join(str(item) for item in violations[:5])[:1000])
        return body

    def run_task(self, body: dict) -> dict:
        self._checked("task-request", body)
        try:
            if "task" in body:
                task = Task.from_dict(body["task"])
            else:
                spec = body["aqc"]
                task = import_task(spec["package"], spec["task_id"], spec["authorization"], spec.get("inputs"), spec.get("domain", "general"), spec.get("criticality", "standard"))
        except (TaskValidationError, AqcImportError) as error:
            raise ApiError(422, "invalid_task", str(error)[:1000]) from None
        timeout = float(body.get("timeout_s", self.runtime.config.scheduler["default_timeout_s"]))
        deadline = time.monotonic() + timeout
        estimate = approx_tokens(task.objective) + sum(approx_tokens(item) for item in (*task.instructions, *task.constraints, *task.context))
        try:
            future = self.runtime.scheduler.submit(lambda load: self.runtime.engine.execute(task, deadline, load), estimate, deadline)
        except Overloaded as error:
            raise ApiError(429, "overloaded", str(error), {"Retry-After": "1"}) from None
        try:
            return future.result(timeout=timeout + RESULT_GRACE_S).to_dict()
        except (FutureTimeout, DeadlineExceeded):
            future.cancel()
            raise ApiError(504, "deadline_exceeded", "the task did not finish before its deadline") from None
        except NoEligibleArm as error:
            raise ApiError(422, "no_eligible_arm", str(error)) from None
        except ModelsUnavailable as error:
            raise ApiError(503, "models_unavailable", str(error), {"Retry-After": str(max(1, math.ceil(error.retry_after_s)))}) from None

    def feedback(self, body: dict) -> dict:
        self._checked("feedback-request", body)
        try:
            self.runtime.feedback.submit(body["experience_id"], body["source"], body["value"], body.get("source_token", ""))
        except FeedbackRejected as error:
            raise ApiError(error.status, error.code, str(error), {"Retry-After": "60"} if error.status == 429 else None) from None
        return {"accepted": True}

    def experience(self, experience_id: str) -> dict:
        record = self.runtime.store.experience(experience_id)
        if record is None:
            raise ApiError(404, "not_found", "unknown experience")
        return record

    def policy(self) -> dict:
        return {**self.runtime.controller.describe(), "history": self.runtime.store.policy_history(20), "events": self.runtime.store.policy_events(20)}

    def submit_candidate(self, body: dict) -> dict:
        self._checked("candidate-request", body)
        try:
            return {"version": self.runtime.registry.submit(body["policy"], body["reason"]), "stage": "shadow"}
        except PolicyRejected as error:
            raise ApiError(422, "policy_rejected", str(error)[:1000]) from None
        except PolicyConflict as error:
            raise ApiError(409, "candidate_in_progress", str(error)) from None

    def examine(self, body: dict) -> dict:
        return self.runtime.controller.request_examination(self._checked("operator-request", body)["reason"])

    def fall_back(self, body: dict) -> dict:
        return self.runtime.controller.operator_fallback(self._checked("operator-request", body)["reason"])

    def ready(self) -> tuple:
        runtime = self.runtime
        checks = {"storage": runtime.store.ping(), "policy": runtime.registry.view().active is not None, "controller": runtime.worker is None or runtime.worker.thread.is_alive(),
                  "scheduler": runtime.scheduler is not None and not runtime.scheduler.stopping, "tools": all(client.process is not None for client in runtime.clients.values())}
        return (200 if all(checks.values()) else 503), {"status": "ready" if all(checks.values()) else "not_ready", "checks": checks, "migrations": runtime.store.migrations()}

    def dispatch(self, method: str, path: str, header: str, body):
        target = EXPERIENCE_ROUTE.match(path)
        route = ROUTES.get((method, "/v1/experiences/{experience_id}" if target else path))
        if route is None:
            known = any(known_path == path for _, known_path in ROUTES)
            raise ApiError(405, "method_not_allowed", "method not allowed") if known else ApiError(404, "not_found", "unknown route")
        _, access, request, success = route
        self.authorize(access, header)
        if request and body is None:
            raise ApiError(400, "invalid_json", "a JSON object body is required")
        if target:
            return success, self.experience(target.group(1))
        handlers = {
            "/health": lambda: {"status": "ok", "service": "adaptive-harness", "version": __version__}, "/openapi.json": lambda: self.document,
            "/metrics": lambda: self.runtime.metrics.render().encode("utf-8"), "/v1/tasks": lambda: self.run_task(body), "/v1/feedback": lambda: self.feedback(body),
            "/v1/reviews": lambda: {"reviews": self.runtime.store.pending_reviews(REVIEW_PAGE)}, "/v1/policy": self.policy, "/v1/policy/diagnostics": self.runtime.controller.diagnostics, "/v1/policy/candidates": lambda: self.submit_candidate(body),
            "/v1/policy/examinations": lambda: self.examine(body), "/v1/policy/fallback": lambda: self.fall_back(body), "/v1/controller/step": self.runtime.controller.step,
        }
        return self.ready() if path == "/ready" else (success, handlers[path]())


def make_handler(app: HarnessApp):
    settings = app.runtime.config.api

    class Handler(BaseHTTPRequestHandler):
        server_version = "adaptive-harness"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = settings["read_timeout_s"]

        def log_message(self, format, *args):
            return

        def _send(self, status, payload, headers=None):
            raw = isinstance(payload, bytes)
            data = payload if raw else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; version=0.0.4" if raw else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if self.close_connection:
                self.send_header("Connection", "close")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _read(self):
            if self.headers.get("Transfer-Encoding") is not None:
                raise ApiError(501, "unsupported_framing", "Transfer-Encoding is not supported; send Content-Length", close=True)
            lengths = self.headers.get_all("Content-Length") or []
            if len(set(lengths)) > 1 or (lengths and not LENGTH_RE.match(lengths[0])):
                raise ApiError(400, "invalid_length", "Content-Length is ambiguous or malformed", close=True)
            size = int(lengths[0]) if lengths else 0
            if size > settings["max_body_bytes"]:
                raise ApiError(413, "payload_too_large", f"request body exceeds {settings['max_body_bytes']} bytes", close=True)
            try:
                data = self.rfile.read(size) if size else b""
            except TimeoutError:
                raise ApiError(408, "request_timeout", "the request body was not received in time", close=True) from None
            if len(data) != size:
                raise ApiError(400, "incomplete_body", "the connection ended before the full body arrived", close=True)
            return data

        def _decode(self, data):
            if not data:
                return None
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                raise ApiError(415, "unsupported_media_type", "Content-Type must be application/json")
            try:
                body = parse_strict(data)
            except ValueError:
                raise ApiError(400, "invalid_json", "the request body is not strict JSON") from None
            if not isinstance(body, dict):
                raise ApiError(400, "invalid_json", "the request body must be a JSON object")
            return body

        def _handle(self):
            path = self.path.split("?", 1)[0]
            try:
                data = self._read()
                route = ROUTES.get((self.command, path))
                if route is not None:
                    app.authorize(route[1], self.headers.get("Authorization", ""))
                status, payload = app.dispatch(self.command, path, self.headers.get("Authorization", ""), self._decode(data))
                app.runtime.metrics.inc("ah_api_requests_total", status=status)
                self._send(status, payload)
            except ApiError as error:
                self.close_connection = self.close_connection or error.close
                app.runtime.metrics.inc("ah_api_requests_total", status=error.status)
                self._send(error.status, {"error": {"code": error.code, "message": str(error)}}, error.headers)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as error:
                app.runtime.logger.log("api_error", path=path[:100], reason=type(error).__name__)
                app.runtime.metrics.inc("ah_api_requests_total", status=500)
                self._send(500, {"error": {"code": "internal_error", "message": "internal error"}})

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _handle

    return Handler


class HarnessServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address, handler, max_connections: int):
        self.slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_server(app: HarnessApp, host: str, port: int) -> HarnessServer:
    if not is_loopback(host) and not app.client_token:
        raise RuntimeError(f"{CLIENT_TOKEN} must be set when binding a non-loopback address")
    return HarnessServer((host, port), make_handler(app), app.runtime.config.api["max_connections"])
