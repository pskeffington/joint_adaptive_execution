import statistics
from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class Objective:
    weights: dict
    budgets: dict

    @classmethod
    def from_config(cls, config) -> "Objective":
        return cls(dict(config.objective["weights"]), dict(config.objective["budgets"]))

    def penalty(self, metrics: dict) -> float:
        observed = {
            "tokens": metrics["tokens_in"] + metrics["tokens_out"],
            "latency_ms": metrics["latency_ms"],
            "cost_usd": metrics["cost_usd"],
            "tool_calls": metrics["tool_calls"],
            "memory_mib_s": metrics["memory_mib_s"] or 0.0,
        }
        return sum(weight * min(1.0, observed[name] / self.budgets[name]) for name, weight in self.weights.items())

    def reward(self, quality: float, metrics: dict) -> float:
        return min(1.0, max(0.0, quality * (1.0 - self.penalty(metrics))))


class Evidence(NamedTuple):
    fit_reward: float
    fit_quality: float
    fit_weight: float
    gate_reward: float
    gate_quality: float
    gate_weight: float


NO_EVIDENCE = Evidence(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def assess(record: dict, feedback, objective: Objective, policy: dict) -> Evidence:
    values = [(value, policy["sources"][source]["trusted"]) for source, value in feedback if source in policy["sources"]]
    trusted = [value for value, is_trusted in values if is_trusted]
    metrics = record["metrics"]
    if record["quality_signal"] == "semantic":
        verified = record["quality"]
        blended = verified
        if values:
            weight = policy["max_weight"]
            blended = (1.0 - weight) * verified + weight * statistics.median(value for value, _ in values)
        return Evidence(objective.reward(blended, metrics), blended, 1.0, objective.reward(verified, metrics), verified, 1.0)
    if not values:
        return NO_EVIDENCE
    usable = 1.0 if record["passed"] else 0.0
    if trusted:
        quality = usable * statistics.median(trusted)
        reward = objective.reward(quality, metrics)
        return Evidence(reward, quality, 1.0, reward, quality, 1.0)
    quality = usable * statistics.median(value for value, _ in values)
    return Evidence(objective.reward(quality, metrics), quality, policy["untrusted_weight"], 0.0, 0.0, 0.0)
