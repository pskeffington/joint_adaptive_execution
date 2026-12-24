import collections
import math
import threading
import time
from dataclasses import dataclass
from itertools import combinations

from .evidence import Group, Rules, Single, judge_single
from .features import ACCEPTANCE_INDEX, FEATURE_NAMES, FEATURE_VERSION, memory_key
from .gate import certified_loss, clamp, differences, estimate, log_wealth, paired, regression_margin
from .lifecycle import DEGRADATION_CONFIRMED, EVIDENCE_UNAVAILABLE, OPERATOR_REQUEST, READY, UNVALIDATED_EXAMINATION, examination_state
from .linalg import dot_sparse, sparse
from .model import consolidate, fit_outcomes
from .monitors import FeedbackMonitor, SequentialDetector, WorkloadMonitor
from .planning import plan_recovery
from .policy import NO_MEMORY, PolicySnapshot, PolicyView
from .reward import Objective, assess

QUALITY_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
RIDGE_FACTORS = (1.0, 1.0 / 3.0, 3.0)
SCREENING_GROUPS = 800
MINIMUM_PAIRS = 30
MINIMUM_BASELINE = 400
MINIMUM_DROP = 0.05
DEPENDENCE_LIMIT = 0.05
UNPROMPTED_FACTOR = 1.5
COVERAGE_FLOOR = 0.25
LABEL_FREE = frozenset({"disagreement", "convergence"})
OPERATIONAL_Z = 3.5
SMALL_SAMPLE_PENALTY = math.log(20.0)
AGREEMENT_REFERENCE = 100
LEARNING_TARGET_LIMIT = 2000
NUMERIC_FEATURES = tuple(FEATURE_NAMES.index(name) for name in ("log_context_tokens", "difficulty_hint"))
CATEGORY_SLICE = slice(1, 1 + sum(name.startswith("category_") for name in FEATURE_NAMES))


@dataclass(frozen=True)
class ControlPlan:
    view: PolicyView
    exploration_rate: float
    canary_share: float
    arm_loss: dict
    shadow_mode: str
    shadow_rate: float
    sentinel_rate: float
    contained: bool
    representatives: tuple = ()


class Controller:
    def __init__(self, config, store, registry, classes, metrics, logger, clock=time.time):
        self.config, self.store, self.registry, self.classes = config, store, registry, classes
        self.metrics, self.logger, self.clock = metrics, logger, clock
        self.objective = Objective.from_config(config)
        self.capabilities = config.learning["capabilities"]
        self.models = {arm_id: arm.model for arm_id, arm in config.arms.items()}
        self.model_pairs = list(combinations(sorted(set(self.models.values())), 2))
        ranked = sorted(config.arms, key=config.recovery["prior_order"].index)
        self.representatives = {model: next(arm for arm in ranked if self.models[arm] == model) for model in sorted(set(self.models.values()))}
        self.rules = Rules({arm: index for index, arm in enumerate(config.recovery["prior_order"])}, self.models, 1 + config.recovery["max_retries"], self.objective)
        self.lock = threading.RLock()
        self.inbox = collections.deque()
        self.adjustable = tuple(name for name, margin in classes.margins.items() if margin > 0.0)
        self.affirmation = math.log(1.0 / config.gates["alpha"])
        self.refutation = math.log(1.0 / config.gates["harm_alpha"])
        self.rebuild()

    def _initial_state(self) -> dict:
        return {
            "change_point": 0, "examination": None, "exploration_from": 0, "last_fit": None, "stage_from": 0, "shortfalls": 0, "baseline": None,
            "monitor_start": 0, "loss_at": None, "arm_loss": {}, "registry": self.config.registry_sha256, "objective": self.config.objective_sha256,
            "position": 0, "feedback_position": 0, "live": 0, "judged_live": 0, "monitors": {}, "workload": None, "feedback": None, "unresolved": None,
            "contained": False, "coverage": [],
        }

    def rebuild(self) -> int:
        with self.lock:
            self.inbox.clear()
            self.registry.refresh(force=True)
            initial, saved = self._initial_state(), self.store.controller_state()
            compatible = saved is not None and (saved["registry"], saved["objective"]) == (initial["registry"], initial["objective"])
            self.state = {**initial, **saved} if compatible else initial
            self.groups, self.index = collections.OrderedDict(), {}
            self.stale = False
            self.feedback_monitor = FeedbackMonitor(self.config.monitoring["expected_feedback_s"], self.config.monitoring["overdue_fraction"])
            self._new_monitors()
            for name, snapshot in self.state["monitors"].items():
                if name in self.monitors:
                    self.monitors[name].restore(snapshot)
            for monitor, snapshot in ((self.workload, self.state["workload"]), (self.feedback_monitor, self.state["feedback"])):
                if snapshot is not None:
                    monitor.restore(snapshot)
            count = self._replay()
            if self.state["loss_at"] is None:
                self._estimate_losses()
            self._publish()
            return count

    def _replay(self) -> int:
        processed, answered = self.state["position"], self.state["feedback_position"]
        records = self.store.experiences_since(self.state["change_point"], 4 * self.config.learning["replay_groups"])
        feedback, late = self.store.feedback_since(records[0]["seq"]) if records else {}, []
        for record in records:
            rows = feedback.get(record["experience_id"], ())
            known = [row for row in rows if row[0] <= answered]
            self._ingest(record, [row[1:] for row in known], known[-1][0] if known else 0, replayed=record["seq"] <= processed)
            late.extend((row[0], record, [item[1:] for item in rows if item[0] <= row[0]]) for row in rows if row[0] > answered)
        for arrival, record, answers in sorted(late, key=lambda item: item[0]):
            self._revise(record, answers, arrival)
        return len(records)

    def _new_monitors(self) -> None:
        cfg, models = self.config.monitoring, self.config.models
        names = ["success", "reward", *(f"{kind}:{model}" for model in models for kind in ("model", "latency", "cost"))]
        self.monitors = {name: SequentialDetector(cfg["reference_tasks"], cfg["slack"], cfg["threshold"]) for name in names}
        self.monitors.update({f"{kind}:{first}~{second}": SequentialDetector(AGREEMENT_REFERENCE, cfg["slack"], cfg["threshold"]) for first, second in self.model_pairs for kind in ("disagreement", "convergence")})
        self.monitors["delivered_quality"] = SequentialDetector(0, 0.0, cfg["threshold"])
        self.workload = WorkloadMonitor(cfg["workload_reference"], cfg["workload_window"], cfg["workload_z"])

    def observe(self, record) -> bool:
        self.inbox.append((record, None, 0))
        return len(self.inbox) >= self.config.learning["interval_experiences"]

    def revise(self, record, answers, arrival: int) -> None:
        self.inbox.append((record, answers, arrival))

    def _current(self, arm_id: str, fingerprint) -> bool:
        arm = self.config.arms.get(arm_id)
        return arm is not None and arm.sha256 == fingerprint

    def _usable_attempts(self, record) -> list:
        if record["feature_version"] != FEATURE_VERSION:
            return []
        usable = []
        for index, attempt in enumerate(record["trajectory"]):
            fingerprint = attempt.get("arm_sha256", record["arm_sha256"] if index == 0 else None)
            if self._current(attempt["arm_id"], fingerprint):
                usable.append(attempt)
        return usable

    def _ingest(self, record, answers=(), arrival: int = 0, replayed: bool = False) -> None:
        self.state["position"] = max(self.state["position"], record["seq"])
        attempts = self._usable_attempts(record)
        if len(attempts) < len(record["trajectory"]):
            self.metrics.inc("ah_incompatible_attempts_total", len(record["trajectory"]) - len(attempts))
        eligible = tuple(arm for arm in record["eligible"] if arm in self.config.arms)
        if not attempts or not eligible:
            return
        intact = len(attempts) == len(record["trajectory"])
        if record["experience_id"] in self.index:
            self.metrics.inc("ah_duplicate_observations_total")
            return
        features, delivered = record["features"], record["stage"] in ("production", "canary")
        live = not replayed and record["seq"] > self.state["monitor_start"] and record["stage"] != "offline"
        group = self.groups.get(record["group_id"])
        if group is None:
            verifiable = features[ACCEPTANCE_INDEX] == 1.0 and record["quality_signal"] == "semantic"
            group = Group(record["seq"], record["plan"], bool(record["sentinel"]), record["workload_class"], sparse(features), memory_key(features), record["task_signature"],
                          eligible, record["policy_version"], record["candidate_version"], self.rules, verifiable, ordinal=record["ordinal"])
            self.groups[record["group_id"]] = group
            self._evict()
        group.cache.clear()
        fresh = []
        for attempt in attempts:
            if attempt["arm_id"] not in group.singles:
                single = Single(attempt["arm_id"], record["seq"], attempt["passed"], attempt["score"], attempt["error_class"], attempt["metrics"], attempt["output_sha256"])
                group.singles[single.arm] = single
                fresh.append(single)
        best = max(range(len(record["trajectory"])), key=lambda index: (record["trajectory"][index]["passed"], record["trajectory"][index]["score"] or 0.0, index))
        self.index[record["experience_id"]] = (group, record["trajectory"][best]["arm_id"], tuple(attempt["arm_id"] for attempt in attempts), intact)
        if delivered:
            group.purpose, group.delivered_arm, group.delivered_sequence = record["purpose"], record["arm_id"], tuple(record["sequence"])
            self.state["live"] = max(self.state["live"], record["ordinal"])
            if record["quality_signal"] != "semantic" and not answers:
                self.feedback_monitor.expect(record["experience_id"], record["created_ts"])
            if not replayed and record["workload_class"] in self.adjustable:
                self.state["coverage"] = [*self.state["coverage"], int(group.watched)][-self.config.monitoring["coverage_window"]:]
        if live:
            if delivered:
                category = str(features[CATEGORY_SLICE].index(1.0)) if 1.0 in features[CATEGORY_SLICE] else "none"
                self.workload.add(f"{record['workload_class']}:{category}", tuple(features[index] for index in NUMERIC_FEATURES))
            for single in fresh:
                self._watch_operations(group, single)
            if self._comparable(group) and not group.compared:
                self._compare_outputs(group, record["seq"])
        self._judge(record, answers, arrival, live)

    def _evict(self) -> None:
        while len(self.groups) > self.config.learning["replay_groups"]:
            _, evicted = self.groups.popitem(last=False)
            self._unindex({id(evicted)})

    def _unindex(self, removed: set) -> None:
        for key in [key for key, entry in self.index.items() if id(entry[0]) in removed]:
            del self.index[key]

    def _judge(self, record, answers, arrival: int, live: bool) -> None:
        group, answer, current, intact = self.index[record["experience_id"]]
        semantic, fresh = record["quality_signal"] == "semantic", []
        for arm in current if semantic else {answer} & set(current):
            single = group.singles[arm]
            recorded = record["quality"] if semantic and arm == answer else 0.0
            if judge_single(single, record["quality_signal"], recorded, answers if arm == answer else (), self.config.feedback, arrival):
                fresh.append(single)
        group.cache.clear()
        if not fresh:
            return
        if live:
            self.state["judged_live"] = max(self.state["judged_live"], record["ordinal"])
            for single in fresh:
                self._watch(group, single.arm, f"model:{self.models[single.arm]}", single.gate_quality if single.error_class is None or single.score is not None else 0.0, "first_pass", record["seq"])
            if record["stage"] in ("production", "canary") and intact:
                evidence = assess(record, answers, self.objective, self.config.feedback)
                self._watch(group, record["arm_id"], "success", evidence.gate_quality, "quality", record["seq"])
                self._watch(group, record["arm_id"], "reward", evidence.gate_reward, "reward", record["seq"])

    def _revise(self, record, answers, arrival: int) -> None:
        self.state["feedback_position"] = max(self.state["feedback_position"], arrival)
        self.feedback_monitor.receive(record["experience_id"], self.clock())
        if record["experience_id"] in self.index:
            self._judge(record, answers, arrival, record["seq"] > self.state["monitor_start"] and record["stage"] != "offline")

    def _predict(self, sx, arm: str, target: str) -> float:
        value = dot_sparse(self.state["baseline"][arm][target], sx)
        return value if target.startswith("log_") else clamp(value)

    def _watch(self, group, arm: str, name: str, observed: float, target: str, seq: int) -> None:
        if self.state["baseline"] is not None:
            self.monitors[name].add(observed, self._predict(group.sx, arm, target), seq)

    def _watch_operations(self, group, single) -> None:
        if self.state["baseline"] is None:
            return
        model = self.models[single.arm]
        for kind, target, value in (("latency", "log_latency", math.log(1.0 + single.metrics["latency_ms"])), ("cost", "log_cost", math.log(1e-9 + single.metrics["cost_usd"]))):
            excess = max(-1.0, min(1.0, value - self._predict(group.sx, single.arm, target)))
            self.monitors[f"{kind}:{model}"].add(0.5 - excess / 2.0, 0.5, single.seq)

    def _compare_outputs(self, group, seq: int) -> None:
        group.compared = True
        for (first, second), share in self._agreement(group).items():
            self.monitors[f"disagreement:{first}~{second}"].add(share, 1.0, seq)
            self.monitors[f"convergence:{first}~{second}"].add(1.0 - share, 1.0, seq)

    def _comparable(self, group) -> bool:
        return group.watched and all(arm in group.singles for arm in self.representatives.values() if arm in group.eligible)

    def _agreement(self, group) -> dict:
        shares = {}
        for first, second in self.model_pairs:
            left, right = (group.singles.get(self.representatives[model]) for model in (first, second))
            if left is not None and right is not None:
                shares[first, second] = float(left.digest is not None and left.digest == right.digest)
        return shares

    def _diverging_models(self) -> list:
        statistics = {pair: self.monitors[f"disagreement:{pair[0]}~{pair[1]}"].statistic for pair in self.model_pairs}
        strongest = max(statistics.values(), default=0.0)
        if strongest <= 0.0 or len(self.model_pairs) < 3:
            return []
        return [model for model in sorted(set(self.models.values())) if all(value >= strongest / 3.0 for pair, value in statistics.items() if model in pair) and all(value < strongest / 3.0 for pair, value in statistics.items() if model not in pair)]

    @property
    def monitoring_gap(self) -> bool:
        cfg, coverage = self.config.monitoring, self.state["coverage"]
        return len(coverage) >= cfg["coverage_window"] and sum(coverage) / len(coverage) < COVERAGE_FLOOR * cfg["sentinel_rate"]

    def _audit_delivery(self, active) -> None:
        if active.kind == "fixed":
            return
        for group in self.groups.values():
            if group.counted or group.active_version != active.version or group.purpose != "policy" or not (group.watched or group.plan == "qualify"):
                continue
            delivered, reference = group.judged(group.delivered_arm, group.delivered_sequence), group.judged(active.reference_arm)
            if delivered is not None and reference is not None:
                group.counted = True
                margin = self.classes.margins[group.workload_class]
                self.monitors["delivered_quality"].add((1.0 + delivered.gate_quality - reference.gate_quality) / 2.0, (1.0 - margin) / 2.0, group.seq)

    def _drain(self) -> int:
        batch = []
        while self.inbox:
            batch.append(self.inbox.popleft())
        batch.sort(key=lambda item: (item[1] is not None, item[2], item[0]["seq"]))
        count = len(batch)
        for record, answers, arrival in batch:
            if answers is None:
                self._ingest(record)
            else:
                self._revise(record, answers, arrival)
        return count

    def _snapshot(self) -> dict:
        self.state["monitors"] = {name: monitor.snapshot() for name, monitor in self.monitors.items()}
        self.state["workload"], self.state["feedback"] = self.workload.snapshot(), self.feedback_monitor.snapshot()
        return self.state

    def _commit(self, operation=None, **changes):
        with self.store.transaction():
            result = operation() if operation else None
            self.state.update(changes)
            self.store.save_controller_state(self._snapshot())
        return result

    def step(self) -> dict:
        with self.lock:
            self.registry.refresh(force=True)
            drained = self._drain()
            self.stale = self.feedback_monitor.evaluate(self.clock())
            self._ensure_baseline()
            outcome = self._advance()
            if self.state["loss_at"] is None or self.live - self.state["loss_at"] >= self.config.learning["refit_interval"]:
                self._estimate_losses()
            self._publish()
            self._commit()
        self.metrics.inc("ah_controller_steps_total", action=outcome["action"])
        self.metrics.set("ah_policy_version", self.plan.view.active.version)
        self.metrics.set("ah_exploration_rate", self.plan.exploration_rate)
        self.metrics.set("ah_feedback_overdue_fraction", self.feedback_monitor.fraction)
        self.metrics.set("ah_unresolved_degradation", float(self.state["unresolved"] is not None))
        for name, monitor in self.monitors.items():
            self.metrics.set("ah_monitor_statistic", monitor.statistic, monitor=name)
        self.metrics.set("ah_monitor_statistic", self.workload.statistic, monitor="workload")
        if outcome["action"] != "steady":
            self.logger.log("controller", action=outcome["action"], version=outcome.get("version"), reason=outcome.get("reason"))
        return {**outcome, "drained": drained, "live": self.live}

    @property
    def live(self) -> int:
        return self.state["live"]

    @property
    def position(self) -> int:
        return self.state["position"]

    def _advance(self) -> dict:
        view, unjudged = self.registry.view(), self.live - self.state["judged_live"]
        if self.state["examination"] is not None:
            return self._examine(view, unjudged)
        self.workload.evaluate()
        self._audit_delivery(view.active)
        alarms = [name for name, monitor in self.monitors.items() if monitor.alarmed]
        if self.workload.alarmed:
            alarms.append("workload")
        if self.stale and self.state["unresolved"] is not None:
            alarms = [name for name in alarms if name.split(":")[0] not in LABEL_FREE]
        if alarms:
            return self._suspect(alarms)
        if view.active.kind == "contextual" and unjudged >= self.config.monitoring["blind_limit_tasks"]:
            return self._fall_back(view.active.reference_arm, EVIDENCE_UNAVAILABLE, {"unjudged_tasks": unjudged, "original_alarms": ""}, quarantine=False)
        if self.state["unresolved"] is not None and not self.stale:
            self.state["unresolved"] = None
        if view.stage == "shadow":
            return self._judge_shadow(view)
        if view.stage == "canary":
            return self._judge_canary(view)
        idle = self.stale or self.monitoring_gap or self.state["unresolved"] is not None or not self.capabilities["routing"]
        return {"action": "steady"} if idle else self._propose(view)

    def request_examination(self, reason: str) -> dict:
        with self.lock:
            self._drain()
            if self.state["examination"] is None:
                self._suspect(["operator"], {"operator_reason": reason})
                self._publish()
            return {"action": "examining", "version": self.plan.view.active.version}

    def operator_fallback(self, reason: str) -> dict:
        with self.lock:
            self._drain()
            reference = self.registry.view().active.reference_arm
            outcome = self._fall_back(reference, OPERATOR_REQUEST, {"operator_reason": reason}, quarantine=False)
            self._estimate_losses()
            self._publish()
            self._commit()
            return outcome

    def describe(self) -> dict:
        with self.lock:
            view, plan = self.registry.view(), self.plan
            candidate = view.candidate
            return {
                "active": {"version": view.active.version, "kind": view.active.kind, "reference_arm": view.active.reference_arm, "certified_loss": view.active.certificate},
                "candidate": None if candidate is None else {"version": candidate.version, "stage": view.stage, "certified_loss": candidate.certificate},
                "live_exploration_rate": plan.exploration_rate, "exploration": {"eligible_rate": self._exploration_rate(), "published_rate": plan.exploration_rate, "suppressed_by": self._suppression(view.stage)}, "canary_share": plan.canary_share, "shadow": {"mode": plan.shadow_mode, "rate": plan.shadow_rate},
                "permitted_degradation": self.classes.margins, "examination": self.state["examination"], "contained": self.state["contained"], "unresolved": self.state["unresolved"],
                "sentinel": {"rate": plan.sentinel_rate, "coverage": sum(self.state["coverage"]) / max(1, len(self.state["coverage"])), "gap": self.monitoring_gap, "diverging_models": self._diverging_models()}, "feedback": {
                    "stale": self.stale, "overdue_fraction": self.feedback_monitor.fraction, "median_lag_s": self.feedback_monitor.median_lag, "pending": len(self.feedback_monitor.pending)},
                "monitors": {**{name: {"statistic": round(monitor.statistic, 4), "state": monitor.state} for name, monitor in self.monitors.items()},
                             "workload": {"statistic": round(self.workload.statistic, 4), "state": "alarmed" if self.workload.alarmed else "active"}},
                "thresholds": {"sequential": self.config.monitoring["threshold"], "workload": self.config.monitoring["workload_z"]}, "live_tasks": self.live,
            }

    def _play(self, group, policy, fallback=None):
        arm = policy.choose(group, group.eligible) or fallback
        return group.judged(arm, policy.sequence(arm))

    def _pairs(self, groups, left, right) -> dict:
        pairs = {}
        for group in groups:
            first, second = left(group), right(group)
            if first is not None and second is not None:
                pairs.setdefault(group.workload_class, []).append((max(first.judged_at, second.judged_at), group.seq, first, second))
        return {name: [(first, second) for _, _, first, second in sorted(items, key=lambda item: item[:2])] for name, items in pairs.items()}

    def _suspect(self, alarms, context=None) -> dict:
        statistics = {name: self.monitors[name].statistic for name in alarms if name in self.monitors}
        origins = [self.monitors[name].origin for name in statistics if self.monitors[name].origin > 0]
        since = min(origins) if origins and "workload" not in alarms else self.position
        detail = {"alarms": ",".join(alarms), "live": self.live, "suspected_since": since, **{f"statistic:{name}": round(value, 3) for name, value in statistics.items()}, **(context or {})}

        def announce():
            self.registry.reject("suspected_degradation", {"alarms": detail["alarms"]})
            self.registry.note("degradation_suspected", detail)

        self._commit(announce, examination={"alarms": list(alarms), "seq": since, "live": self.live})
        for name in alarms:
            self.metrics.inc("ah_monitor_alarms_total", monitor=name)
        return {"action": "degradation_suspected", "version": self.registry.view().active.version, "reason": detail["alarms"]}

    def _examine(self, view, unjudged: int) -> dict:
        cfg, examination = self.config.monitoring, self.state["examination"]
        groups = [group for group in self.groups.values() if group.full and group.plan != "offline" and group.seq > examination["seq"] and group.complete]
        elapsed = self.live - examination["live"]
        status = examination_state(judged=len(groups), required=cfg["examination_tasks"], minimum=MINIMUM_PAIRS, elapsed=elapsed, limit=cfg["examination_limit"],
                                   unjudged=unjudged, blind_limit=cfg["blind_limit_tasks"], stale=self.stale)
        if status in (EVIDENCE_UNAVAILABLE, UNVALIDATED_EXAMINATION):
            return self._leave_unresolved(view, examination, elapsed, status)
        if status != READY:
            contained = self._contain(view, examination, groups)
            return contained or {"action": "examining", "version": view.active.version, "complete": len(groups), "status": status}
        shifted_only = examination["alarms"] == ["workload"]
        degraded = {} if shifted_only else self._degraded_models(groups, examination["alarms"])
        arms = [arm for arm in self.config.arms if all(arm in group.eligible for group in groups)]
        quality = {arm: math.fsum(group.judged(arm).gate_quality for group in groups) / len(groups) for arm in arms}
        reward = {arm: math.fsum(group.judged(arm).gate_reward for group in groups) / len(groups) for arm in arms}
        reference, leader = view.active.reference_arm, max(arms, key=lambda arm: (quality[arm], reward[arm]))
        if reference in arms and self.models[reference] not in degraded:
            advantage = paired([(group.judged(leader), group.judged(reference)) for group in groups], "gate_quality")
            leader = leader if advantage.lower(cfg["confirm_z"]) > 0.0 else reference
        played = [self._play(group, view.active, reference) if group.workload_class in self.adjustable else group.judged(reference) for group in groups]
        dependence = sum(item is not None and item.model in degraded for item in played) / len(groups)
        adjustable = [(item, group.judged(leader)) for group, item in zip(groups, played) if item is not None and group.workload_class in self.adjustable]
        gap, permitted = paired(adjustable, "gate_quality"), max(self.classes.margins.values())
        exceeded = gap.mean < -permitted if shifted_only else gap.upper(self.config.quality["bound_z"]) < -permitted
        unsafe = view.active.kind == "contextual" and gap.count >= MINIMUM_PAIRS and exceeded
        detail = {
            "original_alarms": ",".join(examination["alarms"]), "suspected_since": examination["seq"], "groups": len(groups), "elapsed": elapsed, "degraded": ",".join(sorted(degraded)),
            "dependence": round(dependence, 4), "quality_gap": round(gap.mean, 4), "fallback_quality": round(quality[leader], 4), "previous_reference_quality": round(quality.get(reference, 0.0), 4),
        }
        if degraded:
            self._forget(examination["seq"])
        if dependence > DEPENDENCE_LIMIT or unsafe or leader != reference:
            affected = [
                row["version"] for row in self.store.policies_with_status("retired")
                if row["kind"] == "contextual" or self.models[self.registry.body(row["version"])["fixed_arm"]] in degraded
            ]
            return self._fall_back(leader, DEGRADATION_CONFIRMED, detail, quarantine=dependence > DEPENDENCE_LIMIT or unsafe, affected=affected)
        action = "degradation_isolated" if degraded else "degradation_cleared"
        self._resume(restart=bool(degraded) or "workload" in examination["alarms"])
        self._commit(lambda: self.registry.note(action, detail), examination=None, unresolved=None, contained=False)
        return {"action": action, "version": view.active.version, **detail}

    def _contain(self, view, examination, groups):
        if view.active.kind != "contextual" or self.state["contained"] or self.state["baseline"] is None or len(groups) < MINIMUM_PAIRS:
            return None
        required, evidence = math.log(len(set(self.models.values())) / self.config.monitoring["containment_alpha"]), {}
        for model in sorted(set(self.models.values())):
            monitor = self.monitors[f"model:{model}"]
            center = monitor.center if monitor.ready else 0.0
            evidence[model] = log_wealth([value - center for value in self._residuals(groups, model, "first_pass")], -MINIMUM_DROP, -1.0)
        failing = {model for model, value in evidence.items() if value >= required}
        played = [self._play(group, view.active, view.active.reference_arm) for group in groups if group.workload_class in self.adjustable]
        dependence = sum(item is not None and item.model in failing for item in played) / max(1, len(played))
        if dependence <= DEPENDENCE_LIMIT or self.models[view.active.reference_arm] in failing:
            return None
        detail = {"original_alarms": ",".join(examination["alarms"]), "groups": len(groups), "models": ",".join(sorted(failing)), "dependence": round(dependence, 4), "log_evidence": round(max(evidence[model] for model in failing), 3)}
        self._commit(lambda: self.registry.note("policy_contained", detail), contained=True)
        self.metrics.inc("ah_policy_containments_total")
        return {"action": "policy_contained", "version": view.active.version, **detail}

    def _residuals(self, groups, model: str, target: str) -> list:
        values = []
        for group in groups:
            items = [group.judged(arm) for arm in group.eligible if self.models[arm] == model]
            if items:
                values.append(math.fsum(getattr(item, target) - self._predict(group.sx, item.arm, target) for item in items) / len(items))
        return values

    def _leave_unresolved(self, view, examination, elapsed: int, cause: str) -> dict:
        groups = [group for group in self.groups.values() if group.plan != "offline" and group.seq > examination["seq"] and self._comparable(group)]
        shares = {}
        for group in groups:
            for (first, second), share in self._agreement(group).items():
                shares.setdefault(f"{first}~{second}", []).append(share)
        agreement, diverging = {pair: round(sum(values) / len(values), 4) for pair, values in shares.items()}, self._diverging_models()
        detail = {"cause": cause, "original_alarms": ",".join(examination["alarms"]), "suspected_since": examination["seq"], "elapsed": elapsed, "unjudged_groups": len(groups),
                  "diverging_models": ",".join(diverging), **{f"agreement:{pair}": share for pair, share in agreement.items()}}
        self.metrics.inc("ah_unresolved_examinations_total", cause=cause)
        if view.active.kind == "contextual":
            return self._fall_back(view.active.reference_arm, cause, detail, quarantine=False, unresolved=detail)
        self._resume(restart=False)
        self._commit(lambda: self.registry.note("degradation_unresolved", detail), examination=None, unresolved=detail, contained=False)
        return {"action": "degradation_unresolved", "version": view.active.version, **detail}

    def _degraded_models(self, groups, alarms) -> dict:
        degraded, cfg = {}, self.config.monitoring
        if self.state["baseline"] is None:
            return degraded
        checks = (("model", "first_pass", -1.0, MINIMUM_DROP), ("latency", "log_latency", 1.0, math.log(cfg["latency_ratio"])), ("cost", "log_cost", 1.0, math.log(cfg["cost_ratio"])))
        for model in self.config.models:
            arms = [arm_id for arm_id, arm in self.config.arms.items() if arm.model == model]
            implicated = any(name.endswith(f":{model}") for name in alarms)
            required = cfg["confirm_z"] * (1.0 if implicated else UNPROMPTED_FACTOR)
            for kind, target, direction, minimum in checks:
                monitor, values = self.monitors[f"{kind}:{model}"], self._residuals(groups, model, target)
                center = monitor.center if monitor.ready else 0.0
                offset = center if direction < 0.0 else -2.0 * center
                shift = estimate([direction * (value - offset) for value in values])
                known = cfg["reference_tasks"] / len(arms) if monitor.ready else max(self.state["baseline"][arm]["n_eff"] for arm in arms)
                uncertainty = shift.se * math.sqrt(1.0 + shift.count / max(1.0, known))
                if shift.count >= MINIMUM_PAIRS and shift.mean > max(minimum, required * uncertainty):
                    degraded.setdefault(model, []).append(kind)
        return degraded

    def _forget(self, seq: int) -> None:
        self.state.update(change_point=seq, shortfalls=0)
        self._unindex({id(self.groups.pop(key)) for key in [key for key, group in self.groups.items() if group.seq <= seq]})

    def _fall_back(self, arm, reason, detail, quarantine, affected=(), unresolved=None) -> dict:
        self._resume(restart=True)

        def replace():
            if affected:
                self.registry.quarantine(affected, reason)
            return self.registry.fallback(arm, reason, detail, quarantine)

        version = self._commit(replace, examination=None, unresolved=unresolved, contained=False)
        self.metrics.inc("ah_policy_fallbacks_total", reason=reason)
        return {"action": "fallback", "version": version, "arm": arm, "reason": reason, **detail}

    def _resume(self, restart: bool) -> None:
        self.state.update(exploration_from=self.live + self.config.exploration["cooldown_tasks"], last_fit=None, loss_at=None)
        if restart:
            self.state["baseline"] = None
            self._ensure_baseline()
            return
        for monitor in self.monitors.values():
            monitor.clear()
        self.workload.clear()

    def _samples(self, groups, recovery) -> list:
        outcomes = [group.outcome(arm, recovery.get(arm, ())) for group in groups for arm in group.singles]
        return [item for item in outcomes if item is not None and item.fit_weight > 0.0]

    def _recent(self) -> list:
        return list(self.groups.values())[-self.config.learning["training_groups"]:]

    def _ensure_baseline(self) -> None:
        if self.state["baseline"] is not None:
            return
        samples = self._samples(self._recent(), self.registry.view().active.recovery)
        if len(samples) >= MINIMUM_BASELINE:
            self._start_monitors(fit_outcomes(samples, self.config, self.position))

    def _start_monitors(self, fitted) -> None:
        self.state.update(baseline=fitted, monitor_start=self.position)
        self._new_monitors()
        for group in [group for group in self.groups.values() if self._comparable(group)][-AGREEMENT_REFERENCE:]:
            self._compare_outputs(group, self.position)

    def _qualified_pairs(self, view, reference) -> tuple:
        candidate = view.candidate
        groups = [group for group in self.groups.values() if group.plan == "qualify" and group.candidate_version == candidate.version and group.workload_class in self.adjustable]
        against_reference = self._pairs(groups, lambda group: self._play(group, candidate), lambda group: group.judged(reference))
        against_active = self._pairs(groups, lambda group: self._play(group, candidate), lambda group: self._play(group, view.active, reference))
        return against_reference, [pair for items in against_active.values() for pair in items]

    def _operations(self, pairs) -> tuple:
        gates = self.config.gates
        excess = {name: regression_margin(pairs, name, gates[f"{name}_tolerance"]) for name in ("latency", "cost")}
        errors = paired(pairs, "error")
        detail = {"latency_excess_ms": excess["latency"].mean, "cost_excess_usd": excess["cost"].mean, "error_difference": errors.mean}
        harm = next((f"{name}_harm" for name, value in excess.items() if value.lower(OPERATIONAL_Z) > 0.0), None)
        if harm is None and errors.lower(OPERATIONAL_Z) > gates["error_tolerance"]:
            harm = "error_harm"
        return detail, harm, all(value.mean <= 0.0 for value in excess.values()) and errors.mean <= gates["error_tolerance"]

    def _projected(self, values, threshold: float, remaining: int) -> float:
        gains = [value - threshold for value in values]
        mean, square = math.fsum(gains) / len(gains), math.fsum(gain * gain for gain in gains) / len(gains)
        growth = mean * mean / (2.0 * square) if mean > 0.0 else 0.0
        return log_wealth(values, threshold) + growth * remaining

    def _judge_shadow(self, view) -> dict:
        gates, limits, candidate, margins = self.config.gates, self.config.stages["shadow"], view.candidate, self.classes.margins
        against_reference, against_active = self._qualified_pairs(view, view.active.reference_arm)
        count, waiting = len(against_active), {"action": "steady", "stage": "shadow", "version": candidate.version, "evidence": len(against_active)}
        if count < MINIMUM_PAIRS:
            return waiting
        quality, reward = {name: differences(items, "gate_quality") for name, items in against_reference.items()}, differences(against_active, "gate_reward")
        operational, harm, sound = self._operations(against_active)
        support = {name: log_wealth(values, -margins[name]) for name, values in quality.items()}
        gain = log_wealth(reward, gates["min_reward_gain"])
        detail = {"evidence": count, "reward_difference": estimate(reward).mean, "reward_log_evidence": gain, **operational,
                  **{f"quality_difference:{name}": estimate(values).mean for name, values in quality.items()}, **{f"quality_log_evidence:{name}": value for name, value in support.items()}}
        if any(log_wealth(values, -margins[name], -1.0) >= self.refutation for name, values in quality.items()):
            harm = "quality_harm"
        elif log_wealth(reward, 0.0, -1.0) >= self.refutation:
            harm = "reward_harm"
        if harm:
            return self._reject(harm, detail)
        if count < limits["minimum_evidence"]:
            return waiting
        if sound and gain >= self.affirmation and all(value >= self.affirmation for value in support.values()):
            certificate = {name: 0.0 if margins[name] <= 0.0 else 1.0 for name in margins}
            certificate.update({name: certified_loss(values, margins[name], gates["alpha"]) for name, values in quality.items()})
            self._commit(lambda: self.registry.start_canary(certificate, detail), stage_from=self.live)
            return {"action": "canary_started", "version": candidate.version, **detail}
        remaining = limits["maximum_evidence"] - count
        if remaining <= 0:
            return self._reject("inconclusive", detail)
        if count >= limits["maximum_evidence"] * limits["futility_from"]:
            prospects = [self._projected(values, -margins[name], remaining) for name, values in quality.items()] + [self._projected(reward, gates["min_reward_gain"], remaining)]
            if min(prospects) < self.affirmation * limits["futility_share"]:
                return self._reject("futility", detail)
        return waiting

    def _judge_canary(self, view) -> dict:
        limits, candidate, margins, reference = self.config.stages["canary"], view.candidate, self.classes.margins, view.active.reference_arm
        groups = [group for group in self.groups.values() if group.purpose == "canary" and group.candidate_version == candidate.version]
        delivered = self._pairs(groups, lambda group: group.judged(group.delivered_arm, group.delivered_sequence), lambda group: group.judged(reference))
        flat = [pair for items in delivered.values() for pair in items]
        elapsed, waiting = self.live - self.state["stage_from"], {"action": "steady", "stage": "canary", "version": candidate.version, "evidence": len(flat)}
        if len(flat) >= MINIMUM_PAIRS:
            shadow, _ = self._qualified_pairs(view, reference)
            quality = {name: differences(items, "gate_quality") for name, items in delivered.items()}
            combined = {name: log_wealth(differences(shadow.get(name, []), "gate_quality") + values, -margins[name]) for name, values in quality.items()}
            own = {name: log_wealth(values, -margins[name]) for name, values in quality.items()}
            operational, harm, sound = self._operations(flat)
            detail = {"evidence": len(flat), **operational, **{f"quality_difference:{name}": estimate(values).mean for name, values in quality.items()},
                      **{f"combined_log_evidence:{name}": value for name, value in combined.items()}, **{f"canary_log_evidence:{name}": value for name, value in own.items()}}
            if any(log_wealth(values, -margins[name], -1.0) >= self.refutation for name, values in quality.items()):
                harm = "quality_harm"
            if harm:
                return self._reject(harm, detail)
            affirmed = all(value >= self.affirmation for value in combined.values()) and all(value > 0.0 for value in own.values())
            if len(flat) >= limits["minimum_evidence"] and sound and affirmed:
                self._start_monitors(fit_outcomes(self._samples(self._recent(), candidate.recovery), self.config, self.position))
                version = self._commit(lambda: self.registry.promote(detail), shortfalls=0, last_fit=self.live)
                self.metrics.inc("ah_policy_promotions_total")
                return {"action": "promoted", "version": version, **detail}
            if len(flat) >= limits["maximum_evidence"]:
                return self._reject("noninferiority_unconfirmed", detail)
        return self._reject("expired", {"evidence": len(flat)}) if elapsed >= limits["max_tasks"] else waiting

    def _reject(self, reason, detail) -> dict:
        version = self._commit(lambda: self.registry.reject(reason, detail), shortfalls=self.state["shortfalls"] + 1, last_fit=self.live)
        self.metrics.inc("ah_policy_rejections_total", reason=reason)
        return {"action": "rejected", "version": version, "reason": reason, **detail}

    def _full_groups(self) -> list:
        return [group for group in self.groups.values() if group.full and group.workload_class in self.adjustable and group.complete]

    def _learning_target(self) -> int:
        minimum = self.config.learning["minimum_groups"]
        return min(LEARNING_TARGET_LIMIT, minimum + minimum * self.state["shortfalls"] // 2)

    def _propose(self, view) -> dict:
        learning, last = self.config.learning, self.state["last_fit"]
        if last is not None and self.live - last < learning["refit_interval"]:
            return {"action": "steady"}
        full = self._full_groups()
        if len(full) < self._learning_target():
            return {"action": "steady", "full_groups": len(full)}
        self.state["last_fit"] = self.live
        option, weight, reward, quality = self._search(view, full)
        if option is None or reward.lower(1.0) <= self.config.gates["min_reward_gain"]:
            self.state["shortfalls"] += 1
            return {"action": "steady", "full_groups": len(full)}
        recover, strength, remember = option
        recovery = plan_recovery(self._recent(), self.rules) if recover else {}
        samples = self._samples(self._recent(), recovery)
        fitted = fit_outcomes(samples, self.config, self.position, (strength,))[strength]
        memory = self._memory(samples, fitted) if remember else None
        training = {"kind": "learned", "seq": self.position, "full_groups": len(full), "screened_reward": reward.mean, "screened_quality": quality.mean, "incumbent": view.active.version,
                    "arm_ridge": strength, "uses_memory": remember, "learned_retries": len(recovery), "condition": max(value["condition"] for value in fitted.values())}
        version = self._commit(lambda: self.registry.propose(fitted, weight, training, recovery, memory), stage_from=self.live)
        self.metrics.inc("ah_policy_candidates_total")
        self.metrics.set("ah_model_condition", training["condition"])
        return {"action": "shadow_started", "version": version, "quality_weight": weight, "screened_reward": reward.mean, "screened_quality": quality.mean, "uses_memory": remember, "learned_retries": len(recovery), "arm_ridge": strength}

    def _memory(self, samples, fitted) -> dict:
        learning = self.config.learning
        return consolidate(samples, fitted, learning["memory_shrinkage"], learning["memory_minimum"], learning["memory_signatures"])

    def _search(self, view, full) -> tuple:
        groups, base, reference = self._recent(), self.config.learning["arm_ridge_lambda"], view.active.reference_arm
        strengths = tuple(base * factor for factor in RIDGE_FACTORS) if self.capabilities["tuning"] else (base,)
        parity, screened, fits = {id(group): index % 2 for index, group in enumerate(groups)}, [], {}
        screened = [group for group in full[-SCREENING_GROUPS:] if id(group) in parity and reference in group.eligible]
        allowed = -self.config.gates["screen_slack"] * min(self.classes.margins[name] for name in self.adjustable)
        anchors = {id(group): (group.judged(reference), self._play(group, view.active, reference)) for group in screened}

        def halves(recover):
            if recover not in fits:
                fits[recover] = []
                for fold in range(2):
                    half = [group for group in groups if parity[id(group)] == fold]
                    recovery = plan_recovery(half, self.rules) if recover else {}
                    samples = self._samples(half, recovery)
                    fits[recover].append((recovery, samples, fit_outcomes(samples, self.config, self.position, strengths)))
            return fits[recover]

        def assess_option(option):
            recover, strength, remember = option
            drafts, best = [], None
            for recovery, samples, fitted in halves(recover):
                drafts.append((recovery, fitted[strength], self._memory(samples, fitted[strength]) if remember else NO_MEMORY))
            for weight in QUALITY_WEIGHTS:
                policies = [self._draft(fitted, weight, reference, recovery, memory) for recovery, fitted, memory in drafts]
                pairs = [(self._play(group, policies[1 - parity[id(group)]]), *anchors[id(group)]) for group in screened]
                pairs = [item for item in pairs if all(part is not None for part in item)]
                quality, reward = paired([(chosen, anchor) for chosen, anchor, _ in pairs], "gate_quality"), paired([(chosen, current) for chosen, _, current in pairs], "gate_reward")
                rank = (quality.mean >= allowed, reward.mean if quality.mean >= allowed else quality.mean)
                if quality.upper(1.0) >= allowed and (best is None or rank > best[0]):
                    best = (rank, option, weight, reward, quality)
            return best

        best = assess_option((False, base, False))
        trials = [(True, None, None)] if self.capabilities["recovery"] else []
        trials += [(None, strength, None) for strength in strengths if strength != base]
        trials += [(None, None, True)] if self.capabilities["memory"] else []
        for change in trials:
            current = best[1] if best else (False, base, False)
            trial = assess_option(tuple(new if new is not None else old for new, old in zip(change, current)))
            if trial is not None and (best is None or trial[0] > best[0]):
                best = trial
        return best[1:] if best else (None, None, None, None)

    @staticmethod
    def _draft(fitted, weight, reference, recovery, memory) -> PolicySnapshot:
        return PolicySnapshot({"version": 0, "parent_version": None, "kind": "contextual", "reference_arm": reference, "fixed_arm": None, "quality_weight": weight, "arms": fitted, "recovery": recovery, "memory": memory})

    def _estimate_losses(self) -> None:
        reference, z = self.registry.view().active.reference_arm, self.config.quality["bound_z"]
        observed = {name: {arm: [] for arm in self.config.arms} for name in self.adjustable}
        for group in self.groups.values():
            anchor = group.judged(reference) if group.workload_class in observed else None
            if anchor is None:
                continue
            for arm in group.singles:
                item = group.judged(arm) if arm != reference else None
                if item is not None:
                    observed[group.workload_class][arm].append(anchor.gate_quality - item.gate_quality)
        self.state["arm_loss"] = {
            name: {arm: 0.0 if arm == reference else clamp(estimate(values).upper(z) + SMALL_SAMPLE_PENALTY / len(values)) if len(values) >= MINIMUM_PAIRS else 1.0 for arm, values in arms.items()}
            for name, arms in observed.items()
        }
        self.state["loss_at"] = self.live

    def _exploration_rate(self) -> float:
        cfg, elapsed = self.config.exploration, self.live - self.state["exploration_from"]
        if self.state["examination"] is not None or self.state["unresolved"] is not None or self.stale or self.monitoring_gap or elapsed < 0 or not self.capabilities["routing"]:
            return 0.0
        rate = min(cfg["max_rate"], cfg["start_rate"] + cfg["increase_per_1000_tasks"] * elapsed / 1000.0)
        for name, losses in self.state["arm_loss"].items():
            bounds = [loss for loss in losses.values() if loss > 0.0]
            if bounds:
                rate = min(rate, cfg["quality_share"] * self.classes.margins[name] * len(bounds) / sum(bounds))
        return rate

    def _suppression(self, stage: str):
        reasons = (("examination", self.state["examination"] is not None), ("unresolved", self.state["unresolved"] is not None), ("feedback_overdue", self.stale),
                   ("monitoring_gap", self.monitoring_gap), ("canary", stage == "canary"), ("cooldown", self.live < self.state["exploration_from"]), ("learning_disabled", not self.capabilities["routing"]))
        return next((name for name, applies in reasons if applies), None)

    def _publish(self) -> None:
        view, shadow = self.registry.view(), self.config.stages["shadow"]
        rate, share, watching = 0.0 if view.stage == "canary" else self._exploration_rate(), 0.0, self.config.monitoring["sentinel_rate"]
        if self.state["examination"] is not None:
            mode, sampling = "examine", 1.0
        elif self.stale:
            mode, sampling = "watch", self.config.monitoring["stale_watch_rate"]
        elif not self.capabilities["routing"]:
            mode, sampling = "none", 0.0
        elif view.stage == "shadow":
            mode, sampling = "qualify", shadow["qualification_rate"]
        elif view.stage == "canary":
            mode, sampling, share = "canary", 1.0, self.config.stages["canary"]["share"]
        else:
            searching = view.active.kind == "fixed" and len(self._full_groups()) < self._learning_target()
            mode, sampling = "learn", shadow["learning_rate"] if searching else shadow["monitor_rate"]
        self.plan = ControlPlan(view, rate, share, self.state["arm_loss"], mode, sampling, watching, self.state["contained"], tuple(self.representatives.values()))

    def diagnostics(self) -> dict:
        with self.lock:
            since = [group for group in self.groups.values() if group.plan != "offline" and group.seq > self.state["monitor_start"]]
            pairs = {f"{first}~{second}": sum(self.representatives[first] in group.singles and self.representatives[second] in group.singles for group in since if group.compared) for first, second in self.model_pairs}
            return {
                "sampling": {"mode": self.plan.shadow_mode, "rate": self.plan.shadow_rate, "sentinel_rate": self.plan.sentinel_rate, "representatives": self.representatives},
                "groups": {plan: sum(group.plan == plan for group in since) for plan in sorted({group.plan for group in since})}, "sentinel_groups": sum(group.sentinel for group in since),
                "comparable_groups": sum(self._comparable(group) for group in since), "pair_comparisons": pairs,
                "detectors": {name: {"reference": monitor.count, "center": round(monitor.center, 4), "statistic": round(monitor.statistic, 4), "state": monitor.state} for name, monitor in self.monitors.items()},
                "coverage": sum(self.state["coverage"]) / max(1, len(self.state["coverage"])), "gap": self.monitoring_gap,
                "transitions": [{key: item[key] for key in ("version", "event", "created_at")} for item in reversed(self.store.policy_events(20))],
            }


class ControllerWorker:
    def __init__(self, controller, idle_interval_s: float = 5.0):
        self.controller = controller
        self.idle_interval_s = idle_interval_s
        self.wake = threading.Event()
        self.stopping = False
        self.failures = 0
        self.recoveries = 0
        self.steps = 0
        self.thread = threading.Thread(target=self._run, name="ah-controller", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def notify(self) -> None:
        self.wake.set()

    def _run(self) -> None:
        while not self.stopping:
            self.wake.wait(self.idle_interval_s)
            self.wake.clear()
            self._step()

    def _step(self) -> None:
        try:
            self.controller.step()
            self.steps += 1
        except Exception as error:
            self.failures += 1
            self._report("controller_failed", error)
            try:
                self.controller.rebuild()
                self.recoveries += 1
            except Exception as repeated:
                self._report("controller_recovery_failed", repeated)

    def _report(self, event: str, error: Exception) -> None:
        self.controller.metrics.inc(f"ah_{event}_total")
        self.controller.logger.log(event, reason=type(error).__name__)

    def stop(self, timeout_s: float = 30.0) -> bool:
        self.stopping = True
        self.wake.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=timeout_s)
        return not self.thread.is_alive()
