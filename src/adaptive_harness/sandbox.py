import json
import select
import subprocess
import sys
import threading
from pathlib import Path

from .schema import SchemaError, uses_pattern, validate
from .verify import needs_sandbox, verify

SOURCE_ROOT = str(Path(__file__).resolve().parents[1])
CHILD_PROGRAM = "import sys; sys.path.insert(0, sys.argv[1]); from adaptive_harness.sandbox import serve; serve()"
MEMORY_LIMIT_BYTES = 512 * 1024 * 1024


class EvaluationTimeout(Exception):
    pass


def serve() -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    except (ImportError, ValueError, OSError):
        pass
    for line in sys.stdin.buffer:
        request = json.loads(line)
        try:
            if request["kind"] == "verify":
                score, message = verify(request["spec"], request["value"])
                reply = {"score": score, "message": message}
            else:
                reply = {"violations": [str(item) for item in validate(request["spec"], request["value"])]}
        except (SchemaError, MemoryError) as error:
            reply = {"error": str(error)[:200] or type(error).__name__}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


class Evaluator:
    def __init__(self, timeout_s: float = 1.0, startup_timeout_s: float = 10.0):
        self.timeout_s = timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.lock = threading.Lock()
        self.process = None

    def _start(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-c", CHILD_PROGRAM, SOURCE_ROOT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={},
        )
        self._exchange({"kind": "validate", "spec": True, "value": None}, self.startup_timeout_s)

    def _exchange(self, request, timeout_s):
        self.process.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
        self.process.stdin.flush()
        ready, _, _ = select.select([self.process.stdout], [], [], timeout_s)
        line = self.process.stdout.readline() if ready else b""
        if not line:
            self._stop()
            raise EvaluationTimeout("evaluation exceeded its time or memory limit")
        return json.loads(line)

    def _stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def _isolated(self, request):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self._start()
            try:
                reply = self._exchange(request, self.timeout_s)
            except (BrokenPipeError, OSError):
                self._stop()
                raise EvaluationTimeout("evaluation process exited") from None
        if "error" in reply:
            raise SchemaError(reply["error"])
        return reply

    def verify(self, spec, text: str):
        if not needs_sandbox(spec):
            return verify(spec, text)
        reply = self._isolated({"kind": "verify", "spec": spec, "value": text})
        return reply["score"], reply["message"]

    def violations(self, schema, value) -> list:
        if not uses_pattern(schema):
            return [str(item) for item in validate(schema, value)]
        return self._isolated({"kind": "validate", "spec": schema, "value": value})["violations"]

    def close(self) -> None:
        with self.lock:
            self._stop()
