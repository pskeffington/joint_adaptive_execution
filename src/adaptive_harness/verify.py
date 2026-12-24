import json

from .canonical import parse_strict
from .schema import check_schema, compile_pattern, declared_names, uses_pattern, validate
from .text import last_number

MAX_VERIFIED_CHARS = 200_000
MAX_PATTERN_CHARS = 512
DEFAULT_SIGNAL = {
    "exact": "semantic",
    "contains_all": "semantic",
    "numeric": "semantic",
    "regex": "structural",
    "json_schema": "structural",
}
KINDS = tuple(DEFAULT_SIGNAL) + ("all",)


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_spec(spec, depth: int = 0) -> None:
    if not isinstance(spec, dict):
        raise ValueError("acceptance must be an object")
    if depth > 4:
        raise ValueError("acceptance is nested too deeply")
    kind = spec.get("type")
    if kind not in KINDS:
        raise ValueError(f"unknown verifier type {kind!r}")
    threshold = spec.get("pass_threshold", 1.0)
    if not _finite_number(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("pass_threshold must be in (0, 1]")
    if spec.get("signal", "semantic") not in ("semantic", "structural"):
        raise ValueError("signal must be semantic or structural")
    if kind == "exact" and not isinstance(spec.get("expected"), str):
        raise ValueError("exact requires a string expected value")
    if kind == "contains_all":
        terms = spec.get("terms")
        if not isinstance(terms, list) or not terms or not all(isinstance(term, str) and term for term in terms):
            raise ValueError("contains_all requires non-empty string terms")
    if kind == "numeric" and not (_finite_number(spec.get("expected")) and _finite_number(spec.get("tolerance", 0.0))):
        raise ValueError("numeric requires numeric expected and tolerance values")
    if kind == "regex":
        if not isinstance(spec.get("pattern"), str) or len(spec["pattern"]) > MAX_PATTERN_CHARS:
            raise ValueError(f"regex requires a pattern of at most {MAX_PATTERN_CHARS} characters")
        compile_pattern(spec["pattern"])
    if kind == "json_schema":
        check_schema(spec.get("schema"))
    if kind == "all":
        checks = spec.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("all requires a non-empty checks list")
        for check in checks:
            validate_spec(check, depth + 1)


def signal_of(spec) -> str:
    if spec is None:
        return "none"
    if "signal" in spec:
        return spec["signal"]
    if spec["type"] == "all":
        return "semantic" if any(signal_of(check) == "semantic" for check in spec["checks"]) else "structural"
    return DEFAULT_SIGNAL[spec["type"]]


def needs_sandbox(spec) -> bool:
    if spec["type"] == "all":
        return any(needs_sandbox(check) for check in spec["checks"])
    return spec["type"] == "regex" or (spec["type"] == "json_schema" and uses_pattern(spec["schema"]))


def strip_fences(text: str) -> str:
    body = text.strip()
    if body.startswith("```") and body.endswith("```") and "\n" in body:
        body = body.split("\n", 1)[1][:-3].strip()
    return body


def normalize_output(text: str, wrapped: bool) -> str:
    body = strip_fences(text)
    if not wrapped:
        return body
    try:
        value = parse_strict(body)
    except ValueError:
        return body
    if isinstance(value, dict) and "result" in value:
        result = value["result"]
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return body


def _location(violation, schema) -> str:
    names = declared_names(schema)
    parts = [f"[{part}]" if isinstance(part, int) else f".{part}" if part in names else ".<key>" for part in violation.path]
    return "$" + "".join(parts)[:120]


def verify(spec, text: str):
    text = text[:MAX_VERIFIED_CHARS]
    kind = spec["type"]
    if kind == "exact":
        matched = text.strip() == spec["expected"].strip()
        return (1.0, "matched") if matched else (0.0, "the answer did not equal the expected value")
    if kind == "contains_all":
        fold = (lambda value: value) if spec.get("case_sensitive", True) else str.lower
        haystack = fold(text)
        missing = sum(1 for term in spec["terms"] if fold(term) not in haystack)
        count = len(spec["terms"])
        return (count - missing) / count, f"{missing} of {count} required terms were missing"
    if kind == "numeric":
        found = last_number(text)
        matched = found is not None and abs(found - float(spec["expected"])) <= float(spec.get("tolerance", 0.0))
        return (1.0, "matched") if matched else (0.0, "the numeric answer was missing or outside tolerance")
    if kind == "regex":
        matched = compile_pattern(spec["pattern"]).search(text) is not None
        return (1.0, "matched") if matched else (0.0, "the answer did not match the required pattern")
    if kind == "json_schema":
        try:
            value = parse_strict(strip_fences(text))
        except ValueError:
            return 0.0, "the answer was not valid JSON"
        violations = validate(spec["schema"], value)
        if violations:
            first = violations[0]
            return 0.0, f"the answer violated schema keyword {first.keyword} at {_location(first, spec['schema'])}"
        return 1.0, "matched"
    scores, messages = [], []
    for check in spec["checks"]:
        score, message = verify(check, text)
        scores.append(score)
        if score < check.get("pass_threshold", 1.0):
            messages.append(message)
    return sum(scores) / len(scores), "; ".join(messages) or "matched"


def is_pass(spec, score: float) -> bool:
    return score >= spec.get("pass_threshold", 1.0)
