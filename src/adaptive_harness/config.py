import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .canonical import canonical_sha256, parse_strict
from .classes import CRITICAL_DOMAINS
from .schema import validate

PACKAGE_DIR = Path(__file__).resolve().parent
SCHEMA_DIR = PACKAGE_DIR / "schemas"
MIGRATIONS_DIR = PACKAGE_DIR / "migrations"


class ConfigError(ValueError):
    pass


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model: str
    capabilities: tuple
    price_in_per_mtok: float
    price_out_per_mtok: float
    profile: str = "generic"
    base_url: str = ""
    api_key_env: str = ""
    ca_file: str = ""
    max_tokens_field: str = "max_tokens"
    kv_bytes_per_token: float | None = None
    connect_timeout_s: float = 5.0
    timeout_s: float = 120.0
    max_retries: int = 2
    max_concurrency: int | None = None
    extra_body: dict = field(default_factory=dict)
    simulation: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Arm:
    arm_id: str
    model: str
    template: str
    compression: str
    temperature: float
    max_output_tokens: int
    sha256: str = ""


@dataclass(frozen=True)
class HarnessConfig:
    raw: dict
    models: dict
    arms: dict
    default_arm: str
    objective: dict
    quality: dict
    exploration: dict
    learning: dict
    stages: dict
    gates: dict
    monitoring: dict
    feedback: dict
    recovery: dict
    scheduler: dict
    mcp: dict
    api: dict
    registry_sha256: str
    objective_sha256: str
    quality_sha256: str


SECTIONS = ("objective", "quality", "exploration", "learning", "stages", "gates", "monitoring", "feedback", "recovery", "scheduler", "mcp", "api")


def _require(condition, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _model(name: str, spec: dict) -> ModelSpec:
    _require(spec["provider"] != "openai_compatible" or spec.get("base_url"), f"model {name} requires base_url")
    _require(spec["provider"] != "simulated" or "simulation" in spec, f"model {name} requires simulation parameters")
    reserved = {"model", "messages", "tools", "tool_choice", "response_format", "temperature", "max_tokens", "max_completion_tokens", "stream", "n"}
    clash = reserved & set(spec.get("extra_body", {}))
    _require(not clash, f"model {name} extra_body overrides reserved fields {sorted(clash)}")
    return ModelSpec(name=name, **{**spec, "capabilities": tuple(spec["capabilities"])})


def _arm(spec: dict, models: dict) -> Arm:
    _require(spec["model"] in models, f"arm {spec['arm_id']} references unknown model {spec['model']}")
    model = models[spec["model"]]
    definition = {
        **{key: value for key, value in spec.items() if key != "arm_id"},
        "served_model": model.model,
        "profile": model.profile,
        "capabilities": sorted(model.capabilities),
        "extra_body": model.extra_body,
    }
    return Arm(**spec, sha256=canonical_sha256(definition))


def _check_mcp(mcp: dict) -> None:
    names = [server["name"] for server in mcp["servers"]]
    _require(len(set(names)) == len(names), "MCP server names must be unique")
    tools = [tool for server in mcp["servers"] for tool in server["allowed_tools"]]
    _require(len(set(tools)) == len(tools), "a tool name may be allowlisted on only one MCP server")
    for server in mcp["servers"]:
        unknown = set(server.get("idempotent_tools", ())) - set(server["allowed_tools"])
        _require(not unknown, f"server {server['name']} marks unlisted tools as idempotent: {sorted(unknown)}")
    for capability, candidates in mcp["tool_capabilities"].items():
        unknown = set(candidates) - set(tools)
        _require(not unknown, f"capability {capability} references tools outside every allowlist: {sorted(unknown)}")


def _check_quality(quality: dict) -> None:
    classes = quality["classes"]
    _require(quality["default_class"] in classes, "quality.default_class must name a configured class")
    domains = [domain for spec in classes.values() for domain in spec["domains"]]
    _require(len(set(domains)) == len(domains), "a domain may belong to only one quality class")
    for domain in sorted(CRITICAL_DOMAINS):
        margin = next((spec["margin"] for spec in classes.values() if domain in spec["domains"]), None)
        _require(margin == 0.0, f"domain {domain} must belong to a quality class with zero permitted degradation")


def load_config(source) -> HarnessConfig:
    raw = source if isinstance(source, dict) else parse_strict(Path(source).read_text(encoding="utf-8"))
    violations = validate(load_schema("harness-config"), raw)
    _require(not violations, "; ".join(str(item) for item in violations[:10]))
    models = {name: _model(name, spec) for name, spec in raw["models"].items()}
    ids = [spec["arm_id"] for spec in raw["arms"]]
    _require(len(set(ids)) == len(ids), "arm identifiers must be unique")
    arms = {spec["arm_id"]: _arm(spec, models) for spec in raw["arms"]}
    _require(raw["default_arm"] in arms, "default_arm must reference a configured arm")
    objective, stages = raw["objective"], raw["stages"]
    _require(sum(objective["weights"].values()) < 1.0, "objective weights must sum to less than 1")
    _require(set(objective["weights"]) <= set(objective["budgets"]), "every weighted metric requires a budget")
    _require(raw["exploration"]["start_rate"] <= raw["exploration"]["max_rate"], "exploration.start_rate exceeds exploration.max_rate")
    for name in ("shadow", "canary"):
        _require(stages[name]["minimum_evidence"] <= stages[name]["maximum_evidence"], f"stages.{name}.minimum_evidence exceeds maximum_evidence")
    _require(stages["shadow"]["maximum_evidence"] <= raw["learning"]["replay_groups"], "learning.replay_groups must cover the maximum shadow evidence")
    _require(raw["monitoring"]["examination_limit"] >= raw["monitoring"]["examination_tasks"], "monitoring.examination_limit is below examination_tasks")
    _require(sorted(raw["recovery"]["prior_order"]) == sorted(ids), "recovery.prior_order must list every arm exactly once")
    _check_quality(raw["quality"])
    _check_mcp(raw["mcp"])
    return HarnessConfig(
        raw=raw, models=models, arms=arms, default_arm=raw["default_arm"], **{name: raw[name] for name in SECTIONS},
        registry_sha256=canonical_sha256({"default_arm": raw["default_arm"], "arms": {name: arm.sha256 for name, arm in arms.items()}}),
        objective_sha256=canonical_sha256(objective),
        quality_sha256=canonical_sha256(raw["quality"]["classes"]),
    )
