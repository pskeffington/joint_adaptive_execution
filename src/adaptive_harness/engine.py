import random
import threading
import time
import uuid
from dataclasses import dataclass, replace
from typing import NamedTuple

from .adapters import CircuitBreaker, InferenceError, InferenceRequest
from .canonical import sha256_hex
from .compiler import MAX_LESSONS, compile_prompt
from .failures import ENDPOINT_FAILURES, TERMINAL_FAILURES, classify_failure, follow
from .features import FEATURE_VERSION, featurize, memory_key
from .linalg import sparse
from .memory import RecoveryMemory, lesson_text
from .policy import utc_now
from .reward import Objective
from .sandbox import EvaluationTimeout
from .schema import SchemaError
from .tools import ToolSelection, ToolUnavailable
from .store import RECORD_VERSION
from .text import stable_seed
from .verify import is_pass, normalize_output, signal_of

BYTES_PER_MIB = 1024.0 * 1024.0
NO_TOOLS = ToolSelection((), {})


class NoEligibleArm(Exception):
    pass


class ModelsUnavailable(Exception):
    def __init__(self, retry_after_s: float):
        super().__init__("every capable model endpoint is suspended after repeated failures")
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class Attempt:
    arm: object
    trigger: str | None
    passed: bool
    score: float | None
    message: str
    error_class: str | None
    output: str
    metrics: dict
    usage_basis: str
    prompt: object
    tools: tuple
    external_s: float
    signal: str = "none"
    reused: bool = False

    @property
    def tokens(self) -> int:
        return 0 if self.reused else self.metrics["tokens_in"] + self.metrics["tokens_out"]

    @property
    def cost_usd(self) -> float:
        return 0.0 if self.reused else self.metrics["cost_usd"]

    def record(self) -> dict:
        return {
            "arm_id": self.arm.arm_id, "arm_sha256": self.arm.sha256, "model": self.arm.model, "template": self.arm.template, "compression": self.arm.compression,
            "trigger": self.trigger, "reused": self.reused, "passed": self.passed, "score": self.score, "error_class": self.error_class,
            "failure_class": classify_failure(self.error_class, self.signal),
            "metrics": self.metrics, "usage_basis": self.usage_basis, "context": self.prompt.context_stats, "tools": list(self.tools),
            "prompt_sha256": self.prompt.sha256, "output_sha256": sha256_hex(self.output) if self.output else None,
        }


@dataclass(frozen=True)
class Decision:
    arm_id: str
    propensity: float
    purpose: str
    stage: str = "production"
    balance: float | None = None


@dataclass(frozen=True)
class ExecutionResult:
    task_id: str
    status: str
    output: str
    record: dict
    record_sha256: str
    shadow_arms: tuple = ()

    def to_dict(self) -> dict:
        record = self.record
        return {
            "task_id": self.task_id,
            "status": self.status,
            "output": self.output,
            "workload_class": record["workload_class"],
            "quality_signal": record["quality_signal"],
            "quality": record["quality"],
            "reward": record["reward"],
            "error_class": record["error_class"],
            "metrics": record["metrics"],
            "provenance": {
                "experience_id": record["experience_id"],
                "group_id": record["group_id"],
                "record_sha256": self.record_sha256,
                "created_at": record["created_at"],
                "stage": record["stage"],
                "purpose": record["purpose"],
                "policy_version": record["policy_version"],
                "candidate_version": record["candidate_version"],
                "arm_id": record["arm_id"],
                "arm_sha256": record["arm_sha256"],
                "propensity": record["propensity"],
                "feature_version": record["feature_version"],
                "shadow_arms": list(self.shadow_arms),
                "attempts": record["trajectory"],
            },
        }


class TaskView(NamedTuple):
    sx: list
    memory_key: str
    signature: str


class QualityLedger:
    def __init__(self, classes, cap_tasks: int, balances: dict):
        self.margins = classes.margins
        self.cap_tasks = cap_tasks
        self.balances = {name: balances.get(name, 0.0) for name in self.margins}
        self.lock = threading.Lock()

    def accrue(self, name: str) -> None:
        margin = self.margins[name]
        self.balances[name] = min(self.cap_tasks * margin, self.balances[name] + margin)

    def spend(self, name: str, amount: float) -> bool:
        if amount > self.balances[name] + 1e-12:
            return False
        self.balances[name] -= amount
        return True


class ShadowBudget:
    def __init__(self, capacity: int, accrual: float):
        self.capacity = float(capacity)
        self.accrual = accrual
        self.available = float(capacity)
        self.spent = 0
        self.lock = threading.Lock()

    def earn(self, tokens: int) -> None:
        with self.lock:
            self.available = min(self.capacity, self.available + self.accrual * tokens)

    def spend(self, tokens: int) -> None:
        with self.lock:
            self.available -= tokens
            self.spent += tokens


def _combine(metrics) -> dict:
    memory = [item["memory_mib_s"] for item in metrics]
    return {
        "tokens_in": sum(item["tokens_in"] for item in metrics),
        "tokens_out": sum(item["tokens_out"] for item in metrics),
        "latency_ms": round(sum(item["latency_ms"] for item in metrics), 3),
        "cost_usd": sum(item["cost_usd"] for item in metrics),
        "tool_calls": sum(item["tool_calls"] for item in metrics),
        "memory_mib_s": None if None in memory else sum(memory),
    }


class Engine:
    def __init__(self, config, store, registry, controller, classes, adapters, evaluator, metrics, logger, broker=None, worker=None, seed: int = 0,
                 static_arm=None, id_factory=None, now=utc_now, clock=time.perf_counter, wall_clock=time.time, breaker_clock=time.monotonic):
        self.config, self.store, self.registry, self.controller = config, store, registry, controller
        self.classes, self.adapters, self.evaluator = classes, adapters, evaluator
        self.metrics, self.logger, self.broker, self.worker = metrics, logger, broker, worker
        self.seed, self.static_arm = seed, static_arm
        self.id_factory = id_factory or (lambda: uuid.uuid4().hex)
        self.now, self.clock, self.wall_clock = now, clock, wall_clock
        self.objective = Objective.from_config(config)
        self.recovery = RecoveryMemory(store, config)
        self.max_retries = config.recovery["max_retries"]
        self.breakers = {name: CircuitBreaker(clock=breaker_clock) for name in config.models}
        self.inflight = {name: 0 for name in config.models}
        self.capacity = threading.Condition()
        self.ledger = QualityLedger(classes, config.quality["ledger_cap_tasks"], store.balances())
        self.shadow_budget = ShadowBudget(config.stages["shadow"]["token_capacity"], config.stages["shadow"]["token_accrual"])
        self.sentinel_budget = ShadowBudget(config.monitoring["sentinel_token_capacity"], config.monitoring["sentinel_token_accrual"])
        self.models = {arm_id: arm.model for arm_id, arm in config.arms.items()}
        self.ordinal = store.live_ordinal()
        self.ordinal_lock = threading.Lock()
        self.dispatch = lambda function, tokens: function()
        self.review_sink = None

    def _saturated(self, name: str) -> bool:
        limit = self.config.models[name].max_concurrency
        return limit is not None and self.inflight[name] >= limit

    def eligible_arms(self, task) -> list:
        required = set(task.required_capabilities) | ({"tool_calling"} if task.required_tools else set())
        capable = [arm for arm in self.config.arms.values() if required <= set(self.config.models[arm.model].capabilities)]
        healthy = [arm for arm in capable if self.breakers[arm.model].allow()]
        if capable and not healthy:
            self.metrics.inc("ah_tasks_total", outcome="models_unavailable")
            raise ModelsUnavailable(min(self.breakers[arm.model].retry_after() for arm in capable))
        free = [arm for arm in healthy if not self._saturated(arm.model)]
        return [arm.arm_id for arm in (free or healthy)]

    def _decide(self, plan, workload_class, view, eligible, rng) -> tuple:
        if self.static_arm is not None:
            arm = self.static_arm if self.static_arm in eligible else self.recovery.first(eligible)
            return Decision(arm, 1.0, "static"), arm
        active, candidate, ledger = plan.view.active, plan.view.candidate, self.ledger
        reference = active.reference_arm if active.reference_arm in eligible else self.recovery.first(eligible)
        if self.classes.margins[workload_class] <= 0.0:
            return Decision(reference, 1.0, "protected"), reference
        with ledger.lock:
            ledger.accrue(workload_class)
            greedy, purpose = active.choose(view, eligible) or reference, "policy"
            loss = active.loss_bound(workload_class)
            if plan.contained and active.kind == "contextual":
                greedy, purpose = reference, "contained"
            elif active.kind == "contextual" and not ledger.spend(workload_class, loss):
                greedy, purpose = reference, "budget"
            probability = 1.0
            if plan.canary_share > 0.0 and candidate is not None:
                trial = candidate.choose(view, eligible)
                selected = rng.random() < plan.canary_share
                probability = 1.0 if trial == greedy else 1.0 - plan.canary_share
                if selected and ledger.spend(workload_class, max(0.0, candidate.loss_bound(workload_class) - loss)):
                    chance = 1.0 if trial == greedy else plan.canary_share
                    return Decision(trial, chance, "canary", "canary", ledger.balances[workload_class]), greedy
            elif plan.exploration_rate > 0.0 and len(eligible) > 1:
                losses, others = plan.arm_loss.get(workload_class, {}), [arm for arm in eligible if arm != greedy]
                balance, share = ledger.balances[workload_class], plan.exploration_rate / len(others)
                affordable = [arm for arm in others if losses.get(arm, 1.0) <= balance]
                probability = 1.0 - share * len(affordable)
                slot = int(rng.random() / share)
                if slot < len(affordable):
                    ledger.spend(workload_class, losses.get(affordable[slot], 1.0))
                    return Decision(affordable[slot], share, "exploration", "production", ledger.balances[workload_class]), greedy
            return Decision(greedy, probability, purpose, "production", ledger.balances[workload_class]), greedy

    def _sequence(self, plan, decision) -> tuple:
        if self.static_arm is not None or decision.purpose in ("protected", "budget", "contained"):
            return ()
        owner = plan.view.candidate if decision.stage == "canary" else plan.view.active
        return owner.sequence(decision.arm_id)

    def _sentinel(self, plan, workload_class, ordinal: int) -> bool:
        if self.classes.margins[workload_class] <= 0.0 or self.sentinel_budget.available <= 0.0:
            return False
        return random.Random(stable_seed(self.seed, "sentinel", ordinal)).random() < plan.sentinel_rate

    def _shadow_plan(self, task, plan, workload_class, decision, delivered, greedy, view, eligible, rng, ordinal) -> tuple:
        if self.static_arm is not None or (task.required_tools and not all(self.broker.repeatable(tool) for tool in self.broker.candidates(task.required_tools))):
            return "none", False, []
        mode, active, candidate = plan.shadow_mode, plan.view.active, plan.view.candidate
        every, sentinel, wanted = [(arm, ()) for arm in eligible], self._sentinel(plan, workload_class, ordinal), []
        watched = [(arm, ()) for arm in dict.fromkeys((active.reference_arm, *plan.representatives))]
        reference = active.reference_arm
        if mode == "examine":
            wanted = every
        elif mode == "none":
            wanted = []
        elif self.classes.margins[workload_class] <= 0.0 or (self.shadow_budget.available <= 0.0 and not sentinel):
            mode = "none"
        elif mode != "canary" and (rng.random() >= plan.shadow_rate or self.shadow_budget.available <= 0.0):
            mode = "none"
        elif mode == "watch":
            wanted = watched
        elif mode == "canary":
            mode, wanted = ("canary", [(reference, ())]) if decision.stage == "canary" else ("none", [])
        elif mode == "learn":
            wanted = every
        else:
            trial = candidate.choose(view, eligible)
            wanted = [(reference, ()), (greedy, active.sequence(greedy)), (trial, candidate.sequence(trial))]
        wanted = [*wanted, *(watched if sentinel else ())]
        return mode, sentinel, [item for index, item in enumerate(wanted) if item[0] in eligible and item != delivered and item not in wanted[:index]]

    def _reserve(self, name: str, deadline) -> None:
        with self.capacity:
            while self._saturated(name):
                remaining = None if deadline is None else deadline - time.monotonic()
                if (remaining is not None and remaining <= 0.0) or not self.capacity.wait(remaining):
                    raise InferenceError("timeout", "deadline passed while waiting for model capacity")
            self.inflight[name] += 1

    def _release(self, name: str) -> None:
        with self.capacity:
            self.inflight[name] -= 1
            self.capacity.notify()

    def _infer(self, task, arm, index, prompt, selection, deadline, usage, tools):
        messages, limit = list(prompt.messages), task.max_output_tokens or arm.max_output_tokens
        while True:
            request = InferenceRequest(task.task_id, index, arm, tuple(messages), min(limit, arm.max_output_tokens), selection.definitions,
                                       task.output_schema, deadline)
            self._reserve(arm.model, deadline)
            try:
                result = self.adapters[arm.model].complete(request)
            finally:
                self._release(arm.model)
            usage.append(result)
            if not result.tool_calls or not selection.definitions:
                return result.text
            if len(tools) + len(result.tool_calls) > self.broker.limit:
                raise InferenceError("tool_budget_exceeded", "tool call budget exhausted")
            messages.append({"role": "assistant", "content": result.text or None, "tool_calls": list(result.tool_calls)})
            for call in result.tool_calls:
                message, record = self.broker.invoke(call, selection)
                messages.append(message)
                tools.append(record)

    def _attempt(self, task, arm, index, trigger, deadline) -> Attempt:
        lessons = self.store.lessons(task.signature, MAX_LESSONS) if arm.template == "reflect" and self.static_arm is None else ()
        prompt = compile_prompt(task, arm, lessons)
        selection = self.broker.select(task.required_tools) if task.required_tools else NO_TOOLS
        usage, tools, started = [], [], self.clock()
        output, score, message, error_class, failure_ms = "", None, "", None, 0.0
        breaker = self.breakers[arm.model]
        try:
            if not breaker.begin():
                raise InferenceError("circuit_open", "the model endpoint is suspended after repeated failures", 0.0)
            output = normalize_output(self._infer(task, arm, index, prompt, selection, deadline, usage, tools), prompt.wrapped)
            breaker.record(True)
        except InferenceError as error:
            error_class, message = error.error_class, str(error)
            failure_ms = error.latency_ms if error.latency_ms is not None else 0.0
            if error_class != "circuit_open":
                breaker.record(error_class not in ENDPOINT_FAILURES)
        external_s = self.clock() - started
        if error_class is None and task.acceptance:
            try:
                score, message = self.evaluator.verify(task.acceptance, output)
                error_class = None if is_pass(task.acceptance, score) else "verification_failed"
            except (EvaluationTimeout, SchemaError) as error:
                error_class, message = "verifier_error", str(error)
        latency_ms = sum(item.latency_ms for item in usage) + failure_ms + sum(item["latency_ms"] for item in tools)
        tokens_in = sum(item.tokens_in for item in usage) or prompt.input_tokens
        tokens_out = sum(item.tokens_out for item in usage)
        model = self.config.models[arm.model]
        memory = None
        if model.kv_bytes_per_token is not None:
            memory = (tokens_in + tokens_out / 2.0) * model.kv_bytes_per_token / BYTES_PER_MIB * latency_ms / 1000.0
        metrics = {
            "tokens_in": tokens_in, "tokens_out": tokens_out, "latency_ms": round(latency_ms, 3),
            "cost_usd": tokens_in * model.price_in_per_mtok / 1e6 + tokens_out * model.price_out_per_mtok / 1e6,
            "tool_calls": len(tools), "memory_mib_s": memory,
        }
        basis = "estimated" if not usage or any(item.usage_basis == "estimated" for item in usage) else usage[0].usage_basis
        return Attempt(arm, trigger, error_class is None, score, message, error_class, output, metrics, basis, prompt, tuple(tools), external_s, signal_of(task.acceptance))

    def _next_arm(self, attempt, eligible, tried, sequence):
        candidates = [arm_id for arm_id in eligible if arm_id not in tried and self.breakers[self.models[arm_id]].allow()]
        return follow(sequence, self.recovery.rank, candidates, attempt.error_class, attempt.arm.model, self.models)

    def _run_attempts(self, task, first_arm, eligible, deadline, sequence, memo) -> list:
        attempts, arm_id, trigger, learning = [], first_arm, None, self.static_arm is None
        sequence = sequence if signal_of(task.acceptance) == "semantic" else ()
        for index in range(1 + self.max_retries):
            known = memo.get(arm_id)
            attempt = replace(known, trigger=trigger, reused=True) if known else self._attempt(task, self.config.arms[arm_id], index, trigger, deadline)
            memo.setdefault(arm_id, attempt)
            attempts.append(attempt)
            if index > 0 and learning and not attempt.reused:
                self.store.add_recovery(trigger, f"{arm_id}@{attempt.arm.sha256[:12]}", attempt.passed)
            if attempt.passed or attempt.error_class in TERMINAL_FAILURES:
                break
            if any(not self.broker.repeatable(call["tool"]) for call in attempt.tools):
                break
            if attempt.error_class == "verification_failed" and learning and not attempt.reused:
                self.store.add_lesson(task.signature, lesson_text(attempt.message))
            if deadline is not None and time.monotonic() >= deadline:
                break
            arm_id = self._next_arm(attempt, eligible, [item.arm.arm_id for item in attempts], sequence)
            if arm_id is None:
                break
            trigger = attempt.error_class
        return attempts

    def _record(self, task, workload_class, decision, attempts, eligible, features, view, group_id, plan_name, ordinal, sequence=(), sentinel=False, signal=None, quality=None) -> tuple:
        best = max(enumerate(attempts), key=lambda pair: (pair[1].passed, -1.0 if pair[1].score is None else pair[1].score, pair[0]))[1]
        metrics = _combine([item.metrics for item in attempts])
        if signal is None:
            signal = "none" if best.error_class == "verifier_error" else signal_of(task.acceptance)
            quality = (best.score or 0.0) if signal == "semantic" else None
        record = {
            "experience_id": self.id_factory(), "group_id": group_id, "created_at": self.now(), "created_ts": self.wall_clock(), "stage": decision.stage,
            "purpose": decision.purpose, "plan": plan_name, "ordinal": ordinal, "task_id": task.task_id, "task_signature": task.signature, "workload_class": workload_class,
            "policy_version": view.active.version, "candidate_version": view.candidate.version if view.candidate else None, "arm_id": attempts[0].arm.arm_id,
            "arm_sha256": attempts[0].arm.sha256, "propensity": decision.propensity, "eligible": eligible, "features": features, "feature_version": FEATURE_VERSION,
            "quality_signal": signal, "quality": quality, "passed": best.passed, "first_passed": attempts[0].passed if len(attempts) > 1 or signal != "semantic" else quality >= 1.0,
            "error_class": best.error_class, "reward": None if quality is None else self.objective.reward(quality, metrics), "quality_balance": decision.balance,
            "metrics": metrics, "trajectory": [item.record() for item in attempts], "record_version": RECORD_VERSION, "sentinel": sentinel, "sequence": list(sequence),
        }
        seq, digest = self.store.append_experience(record)
        if self.static_arm is None and self.controller.observe({**record, "seq": seq}) and self.worker is not None:
            self.worker.notify()
        if signal != "semantic" and self.review_sink is not None:
            self.review_sink(record, task, best.output)
        return record, digest, best

    def execute(self, task, deadline=None, load: float = 0.0) -> ExecutionResult:
        started, plan = self.clock(), self.controller.plan
        eligible = self.eligible_arms(task)
        if not eligible:
            self.metrics.inc("ah_tasks_total", outcome="no_eligible_arm")
            raise NoEligibleArm(f"no configured arm satisfies the capabilities required by {task.task_id}")
        with self.ordinal_lock:
            self.ordinal += 1
            ordinal = self.ordinal
        features, workload_class = featurize(task, load), self.classes.classify(task)
        view, rng = TaskView(sparse(features), memory_key(features), task.signature), random.Random(stable_seed(self.seed, "decision", ordinal))
        decision, greedy = self._decide(plan, workload_class, view, eligible, rng)
        sequence, memo = self._sequence(plan, decision), {}
        self.metrics.observe("ah_decision_seconds", self.clock() - started)
        try:
            attempts = self._run_attempts(task, decision.arm_id, eligible, deadline, sequence, memo)
        except ToolUnavailable as error:
            self.metrics.inc("ah_tasks_total", outcome="tool_unavailable")
            raise NoEligibleArm(str(error)) from None
        group_id = self.id_factory()
        plan_name, sentinel, shadows = self._shadow_plan(task, plan, workload_class, decision, (decision.arm_id, sequence), greedy, view, eligible, rng, ordinal)
        record, digest, best = self._record(task, workload_class, decision, attempts, eligible, features, plan.view, group_id, plan_name, ordinal, sequence, sentinel)
        self._report(record, attempts, self.clock() - started - sum(item.external_s for item in attempts))
        tokens = record["metrics"]["tokens_in"] + record["metrics"]["tokens_out"]
        self.shadow_budget.earn(tokens)
        self.sentinel_budget.earn(tokens)
        if shadows:
            context = (task, workload_class, shadows, eligible, features, plan.view, group_id, plan_name, ordinal, sentinel, memo)
            self.dispatch(lambda: self._run_shadows(*context), tokens * len(shadows))
        return ExecutionResult(task.task_id, "succeeded" if best.passed else "failed", best.output, record, digest, tuple(arm for arm, _ in shadows))

    def _run_shadows(self, task, workload_class, shadows, eligible, features, view, group_id, plan_name, ordinal, sentinel, memo) -> None:
        budget, label = (self.sentinel_budget, "sentinel") if sentinel else (self.shadow_budget, plan_name)
        for arm, sequence in shadows:
            attempts = self._run_attempts(task, arm, eligible, None, sequence, memo)
            decision = Decision(arm, 1.0, plan_name if plan_name != "none" else "sentinel", "shadow")
            self._record(task, workload_class, decision, attempts, eligible, features, view, group_id, plan_name, ordinal, sequence, sentinel)
            tokens = sum(attempt.tokens for attempt in attempts)
            budget.spend(tokens)
            self.metrics.inc("ah_shadow_cost_usd_total", sum(attempt.cost_usd for attempt in attempts), plan=label)
            self.metrics.inc("ah_shadow_tokens_total", tokens, plan=label)
            self.metrics.inc("ah_shadow_runs_total", plan=label)

    def run_offline(self, task, labels_only: bool = False) -> tuple:
        eligible, workload_class = self.eligible_arms(task), self.classes.classify(task)
        served = replace(task, acceptance=None) if labels_only else task
        features, group_id, memo = featurize(served), self.id_factory(), {}
        for arm in eligible:
            attempts, signal, quality = self._run_attempts(served, arm, eligible, None, (), memo), None, None
            if labels_only:
                quality = self.evaluator.verify(task.acceptance, attempts[-1].output)[0] if attempts[-1].passed else 0.0
                signal = "semantic"
            decision = Decision(arm, 1.0, "offline", "offline")
            self._record(served, workload_class, decision, attempts, eligible, features, self.registry.view(), group_id, "offline", 0, signal=signal, quality=quality)
        return len(eligible), sum(attempt.tokens for attempt in memo.values()), sum(attempt.cost_usd for attempt in memo.values())

    def _report(self, record, attempts, overhead_s) -> None:
        status, metrics = "succeeded" if record["passed"] else "failed", record["metrics"]
        self.metrics.inc("ah_tasks_total", outcome=status)
        self.metrics.inc("ah_tokens_total", metrics["tokens_in"], direction="in")
        self.metrics.inc("ah_tokens_total", metrics["tokens_out"], direction="out")
        self.metrics.inc("ah_cost_usd_total", metrics["cost_usd"])
        self.metrics.observe("ah_overhead_seconds", overhead_s)
        for item in attempts:
            self.metrics.observe("ah_inference_seconds", item.metrics["latency_ms"] / 1000.0, model=item.arm.model)
            if item.error_class:
                self.metrics.inc("ah_attempt_failures_total", error_class=item.error_class, model=item.arm.model)
        if len(attempts) > 1:
            self.metrics.inc("ah_recoveries_total", outcome=status)
        self.metrics.inc("ah_deliveries_total", purpose=record["purpose"], workload_class=record["workload_class"])
        self.logger.log("task_completed", task_id=record["task_id"], arm_id=record["arm_id"], policy_version=record["policy_version"],
                        status=status, error_class=record["error_class"], latency_ms=metrics["latency_ms"],
                        tokens=metrics["tokens_in"] + metrics["tokens_out"], count=len(attempts))
