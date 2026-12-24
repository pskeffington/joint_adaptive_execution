import json
import re
import sys
import threading
import time

SECONDS_BUCKETS = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
UNIT_BUCKETS = tuple(round(0.1 * i, 1) for i in range(1, 11))
SECRET_RE = re.compile(r"(?i)(bearer\s+[a-z0-9._~+/=-]+|sk-[a-z0-9_-]{8,}|(?:api[_-]?key|token|secret|password)\s*[=:]\s*[^\s,;]+)")
LOG_FIELDS = frozenset({
    "event", "task_id", "arm_id", "policy_version", "status", "error_class", "latency_ms", "tokens", "reason",
    "version", "action", "detail", "count", "path", "code", "server", "tool",
})


def redact(text: str) -> str:
    return SECRET_RE.sub("[REDACTED]", text)


def _labels(labels: dict) -> tuple:
    return tuple(sorted((key, str(value)) for key, value in labels.items()))


def _format_labels(labels: tuple, extra=None) -> str:
    items = list(labels) + ([extra] if extra else [])
    if not items:
        return ""
    return "{" + ",".join(f'{key}="{value}"' for key, value in items) + "}"


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters = {}
        self._gauges = {}
        self._histograms = {}

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        key = (name, _labels(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def total(self, name: str) -> float:
        with self._lock:
            return sum(value for (metric, _), value in self._counters.items() if metric == name)

    def set(self, name: str, value: float, **labels) -> None:
        with self._lock:
            self._gauges[(name, _labels(labels))] = float(value)

    def observe(self, name: str, value: float, buckets=SECONDS_BUCKETS, **labels) -> None:
        key = (name, _labels(labels))
        with self._lock:
            entry = self._histograms.get(key)
            if entry is None:
                entry = self._histograms[key] = {"buckets": buckets, "counts": [0] * len(buckets), "sum": 0.0, "count": 0}
            for index, bound in enumerate(entry["buckets"]):
                if value <= bound:
                    entry["counts"][index] += 1
            entry["sum"] += value
            entry["count"] += 1

    def counter(self, name: str, **labels) -> float:
        with self._lock:
            return self._counters.get((name, _labels(labels)), 0.0)

    def render(self) -> str:
        lines = []
        with self._lock:
            for kind, store in (("counter", self._counters), ("gauge", self._gauges)):
                for name in sorted({key[0] for key in store}):
                    lines.append(f"# TYPE {name} {kind}")
                    for (metric, labels), value in sorted(store.items()):
                        if metric == name:
                            lines.append(f"{name}{_format_labels(labels)} {value:g}")
            for name in sorted({key[0] for key in self._histograms}):
                lines.append(f"# TYPE {name} histogram")
                for (metric, labels), entry in sorted(self._histograms.items()):
                    if metric != name:
                        continue
                    for bound, count in zip(entry["buckets"], entry["counts"]):
                        lines.append(f"{name}_bucket{_format_labels(labels, ('le', f'{bound:g}'))} {count}")
                    lines.append(f"{name}_bucket{_format_labels(labels, ('le', '+Inf'))} {entry['count']}")
                    lines.append(f"{name}_sum{_format_labels(labels)} {entry['sum']:g}")
                    lines.append(f"{name}_count{_format_labels(labels)} {entry['count']}")
        return "\n".join(lines) + "\n"


class JsonLogger:
    def __init__(self, stream=None, enabled: bool = True):
        self.stream = stream or sys.stderr
        self.enabled = enabled
        self._lock = threading.Lock()

    def log(self, event: str, **fields) -> None:
        if not self.enabled:
            return
        record = {"ts": round(time.time(), 3), "event": event}
        for key, value in fields.items():
            if key in LOG_FIELDS:
                record[key] = redact(value) if isinstance(value, str) else value
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self.stream.write(line + "\n")
            self.stream.flush()
