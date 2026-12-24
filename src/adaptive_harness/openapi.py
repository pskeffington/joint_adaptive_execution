import copy

from . import __version__
from .config import load_schema

ERROR = {"type": "object", "required": ["error"], "properties": {"error": {"type": "object", "required": ["code", "message"], "properties": {"code": {"type": "string"}, "message": {"type": "string"}}}}}
OPEN, CLIENT, OPERATOR = "none", "client", "operator"
ROUTES = {
    ("GET", "/health"): ("Liveness", OPEN, None, 200),
    ("GET", "/ready"): ("Readiness of storage, policy, controller and tools", OPEN, None, 200),
    ("GET", "/openapi.json"): ("This document", OPEN, None, 200),
    ("GET", "/metrics"): ("Prometheus metrics", CLIENT, None, 200),
    ("POST", "/v1/tasks"): ("Execute one task or one authorized AQC task", CLIENT, "task-request", 200),
    ("GET", "/v1/experiences/{experience_id}"): ("Recorded evidence for one execution", CLIENT, None, 200),
    ("POST", "/v1/feedback"): ("Submit one source's rating of an execution", CLIENT, "feedback-request", 202),
    ("GET", "/v1/reviews"): ("Outputs awaiting independent review, without strategy identity", OPERATOR, None, 200),
    ("GET", "/v1/policy"): ("Active policy, candidate stage, limits and monitor state", CLIENT, None, 200),
    ("GET", "/v1/policy/diagnostics"): ("Sampling coverage, detector references and statistics, and recent transitions", CLIENT, None, 200),
    ("POST", "/v1/policy/candidates"): ("Submit a policy to the shadow stage", OPERATOR, "candidate-request", 201),
    ("POST", "/v1/policy/examinations"): ("Suspend exploration and requalify against current traffic", OPERATOR, "operator-request", 202),
    ("POST", "/v1/policy/fallback"): ("Return to the current validated fallback", OPERATOR, "operator-request", 200),
    ("POST", "/v1/controller/step"): ("Process queued evidence now", OPERATOR, None, 200),
}


def _request_schema(name: str) -> dict:
    schema = copy.deepcopy(load_schema(name))
    schema.pop("$schema")
    return schema


def document() -> dict:
    paths = {}
    for (method, path), (summary, access, request, success) in ROUTES.items():
        operation = {
            "summary": summary,
            "responses": {str(success): {"description": "Success", "content": {"text/plain" if path == "/metrics" else "application/json": {"schema": {"type": "string" if path == "/metrics" else "object"}}}},
                          "default": {"description": "Structured error", "content": {"application/json": {"schema": ERROR}}}},
        }
        if access != OPEN:
            operation["security"] = [{access: []}]
        if request:
            operation["requestBody"] = {"required": True, "content": {"application/json": {"schema": _request_schema(request)}}}
        if "{experience_id}" in path:
            operation["parameters"] = [{"name": "experience_id", "in": "path", "required": True, "schema": {"type": "string", "pattern": "^[A-Za-z0-9]{1,64}$"}}]
        paths.setdefault(path, {})[method.lower()] = operation
    bearer = {"type": "http", "scheme": "bearer"}
    return {
        "openapi": "3.1.0", "info": {"title": "Adaptive Inference Harness", "version": __version__, "license": {"name": "MIT", "identifier": "MIT"}},
        "paths": paths, "components": {"securitySchemes": {CLIENT: bearer, OPERATOR: bearer}},
    }
