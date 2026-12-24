import math
import statistics
from dataclasses import dataclass, field

from .failures import TERMINAL_FAILURES, follow


@dataclass(frozen=True)
class Rules:
    rank: dict
    models: dict
    attempts: int
    objective: object


@dataclass
class Single:
    arm: str
    seq: int
    passed: bool
    score: float | None
    error_class: str | None
    metrics: dict
    digest: str | None
    quality: float = 0.0
    fit_weight: float = 0.0
    gate_quality: float = 0.0
    gate_weight: float = 0.0
    judged_at: int = 0


@dataclass(frozen=True)
class Outcome:
    arm: str
    model: str
    seq: int
    sx: list
    memory_key: str
    signature: str
    quality: float
    reward: float
    fit_weight: float
    gate_quality: float
    gate_reward: float
    gate_weight: float
    judged_at: int
    first_pass: float
    latency: float
    cost: float
    tokens: float
    error: float
    log_latency: float
    log_cost: float
    attempts: int
    path: tuple


@dataclass
class Group:
    seq: int
    plan: str
    sentinel: bool
    workload_class: str
    sx: list
    memory_key: str
    signature: str
    eligible: tuple
    active_version: int
    candidate_version: int | None
    rules: Rules
    verifiable: bool = False
    purpose: str = ""
    delivered_arm: str = ""
    delivered_sequence: tuple = ()
    ordinal: int = 0
    counted: bool = False
    compared: bool = False
    singles: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)

    @property
    def full(self) -> bool:
        return self.plan in ("offline", "learn", "examine")

    @property
    def watched(self) -> bool:
        return self.full or self.sentinel or self.plan == "watch"

    @property
    def observed(self) -> bool:
        return all(arm in self.singles for arm in self.eligible)

    @property
    def complete(self) -> bool:
        return self.observed and all(self.judged(arm) for arm in self.eligible)

    def outcome(self, arm, sequence=()):
        key = (arm, tuple(sequence))
        if key not in self.cache:
            self.cache[key] = compose(self, arm, sequence)
        return self.cache[key]

    def judged(self, arm, sequence=()):
        result = self.outcome(arm, sequence)
        return result if result is not None and result.gate_weight > 0.0 else None


def judge_single(single, quality_signal: str, recorded_quality, answers, policy: dict, arrival: int) -> bool:
    known = single.gate_weight > 0.0
    values = [(value, policy["sources"][source]["trusted"]) for source, value in answers if source in policy["sources"]]
    if quality_signal == "semantic":
        verified = recorded_quality if single.score is None else single.score
        blended = (1.0 - policy["max_weight"]) * verified + policy["max_weight"] * statistics.median(value for value, _ in values) if values else verified
        single.quality, single.fit_weight, single.gate_quality, single.gate_weight = blended, 1.0, verified, 1.0
    elif values:
        trusted, usable = [value for value, is_trusted in values if is_trusted], 1.0 if single.passed else 0.0
        single.quality = usable * statistics.median(trusted or [value for value, _ in values])
        single.fit_weight = 1.0 if trusted else policy["untrusted_weight"]
        single.gate_quality, single.gate_weight = (single.quality, 1.0) if trusted else (0.0, 0.0)
    newly = not known and single.gate_weight > 0.0
    if newly:
        single.judged_at = arrival
    return newly


def compose(group, first, sequence=()):
    rules, tried, arm, best = group.rules, [], first, None
    totals = {"tokens_in": 0, "tokens_out": 0, "latency_ms": 0.0, "cost_usd": 0.0, "tool_calls": 0, "memory_mib_s": 0.0}
    while True:
        single = group.singles.get(arm)
        if single is None:
            return None
        tried.append(arm)
        for name in totals:
            totals[name] += single.metrics[name] or 0
        rank = (single.passed, -1.0 if single.score is None else single.score)
        if best is None or rank >= best[0]:
            best = (rank, single)
        if single.passed or single.error_class in TERMINAL_FAILURES or len(tried) >= rules.attempts:
            break
        arm = follow(sequence if group.verifiable else (), rules.rank, [item for item in group.eligible if item not in tried], single.error_class, rules.models[arm], rules.models)
        if arm is None:
            break
    answer, opening = best[1], group.singles[first]
    return Outcome(
        arm=first, model=rules.models[first], seq=opening.seq, sx=group.sx, memory_key=group.memory_key, signature=group.signature,
        quality=answer.quality, reward=rules.objective.reward(answer.quality, totals), fit_weight=answer.fit_weight,
        gate_quality=answer.gate_quality, gate_reward=rules.objective.reward(answer.gate_quality, totals), gate_weight=answer.gate_weight, judged_at=answer.judged_at,
        first_pass=opening.gate_quality if opening.error_class is None or opening.score is not None else 0.0, latency=totals["latency_ms"], cost=totals["cost_usd"], tokens=totals["tokens_in"] + totals["tokens_out"],
        error=float(answer.error_class not in (None, "verification_failed")), log_latency=math.log(1.0 + opening.metrics["latency_ms"]), log_cost=math.log(1e-9 + opening.metrics["cost_usd"]), attempts=len(tried), path=tuple(tried),
    )
