ENDPOINT_FAILURES = frozenset({"timeout", "connection", "http_5xx", "rate_limited", "invalid_response", "tls_verification"})
RETRY_ELSEWHERE = ENDPOINT_FAILURES | {"circuit_open"}
TERMINAL_FAILURES = frozenset({"verifier_error", "tool_budget_exceeded"})
FAILURE_CLASSES = {
    "timeout": "timeout", "rate_limited": "resource_exhaustion", "connection": "endpoint_unavailable", "http_5xx": "endpoint_unavailable", "http_4xx": "request_rejected",
    "http_unexpected": "endpoint_unavailable", "tls_verification": "endpoint_unavailable", "circuit_open": "endpoint_unavailable", "invalid_response": "invalid_response",
    "tool_budget_exceeded": "tool_failure", "verifier_error": "verifier_failure",
}


def classify_failure(error_class, signal: str):
    if error_class is None:
        return None
    if error_class == "verification_failed":
        return "incorrect_output" if signal == "semantic" else "invalid_structured_output"
    return FAILURE_CLASSES.get(error_class, "unclassified")


def follow(sequence, rank, candidates, failure, failed_model, models):
    if failure in RETRY_ELSEWHERE:
        candidates = [arm for arm in candidates if models[arm] != failed_model] or candidates
    if not candidates:
        return None
    return next((arm for arm in sequence if arm in candidates), None) or min(candidates, key=rank.__getitem__)
