import collections
import math
import threading

from .drift import DriftMonitor
from .features import DIMENSION, FEATURE_VERSION
from .gate import Contrast, GateRow, clamp, forecast, look_quantile, summarize
from .linalg import dot_sparse, sparse
from .model import OutcomeModel
from .policy import PolicySnapshot
from .reward import NO_EVIDENCE, Objective, assess

CONTEXT_SAMPLE = 300
QUALITY_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


class Learner:
    def __init__(self, config, store, registry, metrics, logger):
        self.config = config
        self.store = store
        self.registry = registry
        self.metrics = metrics
        self.logger = logger
        self.objective = Objective.from_config(config)
        self.lock = threading.RLock()
        self.inbox = collections.deque()
        self.promotion_z = look_quantile(config.rollout["alpha"], len(config.rollout["looks"]))
        self._reset()

    def _reset(self) -> None:
        self.model = OutcomeModel(self.config)
        self.contexts = collections.deque(maxlen=CONTEXT_SAMPLE)
        self.window = None
        self.contrast = None
        self.monitor = None
        self.alarmed = False
        self.last_fit = 0

    def _row(self, record, feedback):
        known = record["feature_version"] == FEATURE_VERSION and record["arm_id"] in self.config.arms
        known = known and record["arm_sha256"] == self.config.arms[record["arm_id"]].sha256
        evidence = assess(record, feedback, self.objective, self.config.feedback) if known else NO_EVIDENCE
        eligible = tuple(record["eligible"])
        row = GateRow(record["seq"], sparse(record["features"]), eligible, eligible.index(record["arm_id"]), record["propensity"],
                      evidence.gate_reward, evidence.gate_quality, evidence.gate_weight)
        return row, evidence

    def _ingest(self, record, feedback=()) -> None:
        row, evidence = self._row(record, feedback)
        self.model.advance(row.seq)
        if evidence.fit_weight > 0.0:
            self.model.add(record["arm_id"], row.seq, row.sx, evidence.fit_reward, evidence.fit_quality, evidence.fit_weight)
        if set(row.eligible) <= set(self.config.arms):
            self.contexts.append((row.sx, row.eligible))
        self._watch(record, row)
        if self._in_window(record):
            self.contrast.put(row)

    def _revise(self, record, previous, current) -> None:
        if record["seq"] <= self.model.position - self.config.learning["replay_capacity"]:
            return
        _, before = self._row(record, previous)
        row, after = self._row(record, current)
        for evidence, sign in ((before, -1.0), (after, 1.0)):
            if evidence.fit_weight > 0.0:
                self.model.add(record["arm_id"], row.seq, row.sx, evidence.fit_reward, evidence.fit_quality, sign * evidence.fit_weight)
        if before.gate_weight <= 0.0:
            self._watch(record, row)
        if self._in_window(record):
            self.contrast.replace(row)

    def _in_window(self, record) -> bool:
        if self.contrast is None or record["seq"] <= self.window[2]:
            return False
        return (record["policy_version"], record["secondary_version"]) == self.window[:2]

    def _watch(self, record, row) -> None:
        if self.window is None or record["policy_version"] != self.window[0] or record["seq"] <= self.window[2]:
            return
        if row.weight > 0.0 and not record["explored"]:
            predicted = clamp(dot_sparse(self.watched.reward[row.eligible[row.chosen]], row.sx))
            self.alarmed = self.monitor.add(row.reward - predicted) or self.alarmed

    def _sync(self, view) -> None:
        window = (*view.pair, view.window_start)
        if window == self.window:
            return
        drift, renewed = self.config.drift, self.window is None or (window[0], window[2]) != (self.window[0], self.window[2])
        self.window, self.contrast = window, None
        if renewed:
            self.watched, self.alarmed = view.active, False
            self.monitor = DriftMonitor(drift["reference_tasks"], drift["slack"], drift["threshold"])
            for record in self.store.policy_experiences(view.active.version, view.window_start, self.model.position):
                self._watch(record, self._row(record, self.store.feedback(record["experience_id"]))[0])
        if view.secondary is None:
            return
        rollout = self.config.rollout
        limit = rollout["canary_max_tasks"] if view.role in ("canary", "probation") else rollout["regression_window"]
        candidate, baseline = (view.secondary, view.active) if view.role == "canary" else (view.active, view.secondary)
        self.contrast = Contrast(candidate, baseline, limit)
        for record in self.store.pair_experiences(view.pair, view.window_start, limit):
            if record["seq"] <= self.model.position:
                self.contrast.put(self._row(record, self.store.feedback(record["experience_id"]))[0])

    def rebuild(self) -> int:
        with self.lock:
            self.inbox.clear()
            self._reset()
            records = self.store.recent_experiences(self.config.learning["replay_capacity"])
            if records:
                self.model.position = self.model.reference = records[0]["seq"]
                feedback = self.store.feedback_since(records[0]["seq"])
                for record in records:
                    self._ingest(record, feedback.get(record["experience_id"], ()))
            self.last_fit = self.model.position
            self._sync(self.registry.view())
            return len(records)

    def observe(self, record) -> bool:
        self.inbox.append((record, None, None))
        return len(self.inbox) >= self.config.learning["interval_experiences"]

    def revise(self, record, previous, current) -> None:
        self.inbox.append((record, previous, current))

    def _drain(self) -> int:
        count = 0
        while self.inbox:
            record, previous, current = self.inbox.popleft()
            if current is None:
                self._ingest(record)
            else:
                self._revise(record, previous, current)
            count += 1
        return count

    def step(self) -> dict:
        with self.lock:
            self.registry.refresh(force=True)
            view = self.registry.view()
            self._sync(view)
            drained = self._drain()
            if self.alarmed:
                outcome = self._respond_to_drift(view)
            elif view.role == "canary":
                outcome = self._judge_canary(view)
            elif view.secondary is not None:
                outcome = self._judge_active(view)
            else:
                outcome = {"action": "idle"}
            if outcome["action"] in ("idle", "monitoring", "confirmed"):
                outcome = {**outcome, **self._propose()}
            self._sync(self.registry.view())
            pruned = 0
            if self.store.experience_count() > 1.1 * self.config.storage["max_experiences"]:
                pruned = self.store.prune(self.config.storage["max_experiences"])
        self.metrics.inc("ah_learning_steps_total", action=outcome["action"])
        self.metrics.set("ah_policy_version", self.registry.view().active.version)
        if outcome["action"] not in ("idle", "monitoring", "testing"):
            self.logger.log("learning_step", action=outcome["action"], version=outcome.get("version"), reason=outcome.get("reason"))
        return {**outcome, "drained": drained, "pruned": pruned}

    def _respond_to_drift(self, view) -> dict:
        detail = {"seq": self.model.position, "statistic": self.monitor.statistic, "reference_residual": self.monitor.center}
        if view.role == "canary":
            self.registry.reject_canary("drift", detail)
        self.model.forget(self.config.drift["retention"])
        comparator = self.registry.reexamine(self.model.position, detail)
        self.last_fit = self.model.position
        self.metrics.inc("ah_drift_alarms_total")
        return {"action": "drift_detected", "version": view.active.version, "comparator": comparator, **detail}

    def _judge(self, evidence, allowance):
        reward, quality = summarize(evidence)
        harm_z = self.config.rollout["harm_z"]
        detail = {
            "evidence_tasks": len(evidence), "window_tasks": self.contrast.observed, "reward_difference": reward.mean, "reward_se": reward.se,
            "quality_difference": quality.mean, "quality_se": quality.se, "quality_allowance": allowance,
        }
        harm = "reward_harm" if reward.upper(harm_z) < 0.0 else "quality_harm" if quality.upper(harm_z) < -allowance else None
        return reward, quality, harm, detail

    def _judge_canary(self, view) -> dict:
        rollout, version = self.config.rollout, view.secondary.version
        evidence = self.contrast.evidence()
        looks, done = rollout["looks"], self.registry.looks_done(version)
        if len(evidence) >= rollout["harm_min_samples"]:
            allowance = self.registry.quality_allowance(view.active.version)
            reward, quality, harm, detail = self._judge(evidence, allowance)
            if harm:
                return self._reject(version, harm, detail)
            if len(evidence) >= looks[done]:
                done += 1
                self.registry.record_look(version, done)
                if reward.lower(self.promotion_z) > rollout["min_improvement"] and quality.lower(self.promotion_z) > -allowance:
                    self.registry.promote_canary(quality.mean, {"look": done, "z": self.promotion_z, **detail})
                    self.metrics.inc("ah_policy_promotions_total")
                    return {"action": "promoted", "version": version, "look": done, **detail}
                if done == len(looks):
                    return self._reject(version, "inconclusive", detail)
                projection = self.promotion_z * math.sqrt(len(evidence) / looks[-1])
                if done > 1 and (reward.lower(projection) <= rollout["min_improvement"] or quality.lower(projection) <= -allowance):
                    return self._reject(version, "futility", detail)
        if self.contrast.observed >= rollout["canary_max_tasks"]:
            return self._reject(version, "expired", {"evidence_tasks": len(evidence), "window_tasks": self.contrast.observed})
        return {"action": "testing", "version": version, "evidence_tasks": len(evidence)}

    def _reject(self, version, reason, detail) -> dict:
        self.registry.reject_canary(reason, detail)
        self.last_fit = self.model.position
        self.metrics.inc("ah_policy_rejections_total", reason=reason)
        return {"action": "rejected", "version": version, "reason": reason, **detail}

    def _judge_active(self, view) -> dict:
        rollout = self.config.rollout
        evidence = self.contrast.evidence()
        detail, quality_change = {"evidence_tasks": len(evidence), "window_tasks": self.contrast.observed}, 0.0
        if len(evidence) >= rollout["harm_min_samples"]:
            _, quality, harm, detail = self._judge(evidence, rollout["quality_margin"])
            quality_change = quality.mean
            if harm:
                restored = self.registry.rollback(harm, detail)
                self.last_fit = self.model.position
                self.metrics.inc("ah_policy_rollbacks_total", reason=harm)
                return {"action": "rollback", "version": view.active.version, "restored": restored, "reason": harm, **detail}
        if view.role == "probation" and (len(evidence) >= rollout["probation_tasks"] or self.contrast.observed >= rollout["canary_max_tasks"]):
            self.registry.confirm_active(quality_change, detail)
            return {"action": "confirmed", "version": view.active.version, **detail}
        return {"action": "monitoring", "version": view.active.version, **detail}

    def _propose(self) -> dict:
        learning, rollout, view = self.config.learning, self.config.rollout, self.registry.view()
        if view.role not in ("none", "holdback") or self.model.position - self.last_fit < learning["refit_interval"] or not self.contexts:
            return {}
        total = self.model.effective_samples()
        if total < learning["min_samples"]:
            return {}
        self.last_fit = self.model.position
        arms, allowance = self.model.fit(), self.registry.quality_allowance(view.active.version)
        gamma = self.config.exploration["gamma_scale"] * math.sqrt(len(self.config.arms) * total / DIMENSION)
        for quality_weight in QUALITY_WEIGHTS:
            candidate = PolicySnapshot(None, None, arms, quality_weight, gamma, self.config.exploration["cap"])
            reward, quality = forecast(self.contexts, candidate, view.active, rollout["canary_share"], rollout["looks"][-1])
            if quality.lower(self.promotion_z) > -allowance:
                break
        prediction = {"predicted_reward": reward.mean, "predicted_quality": quality.mean, "quality_weight": quality_weight}
        if reward.mean <= rollout["min_improvement"] or quality.mean <= -allowance:
            return prediction
        training = {"kind": "learned", "seq": self.model.position, "effective_samples": total, "incumbent": view.active.version, **prediction}
        version = self.registry.start_canary(arms, quality_weight, gamma, training)
        self.metrics.inc("ah_policy_canaries_total")
        return {"action": "canary_started", "version": version, **prediction}


class LearnerWorker:
    def __init__(self, learner, idle_interval_s: float = 5.0):
        self.learner = learner
        self.idle_interval_s = idle_interval_s
        self.wake = threading.Event()
        self.stopping = False
        self.failures = 0
        self.thread = threading.Thread(target=self._run, name="ah-learner", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def notify(self) -> None:
        self.wake.set()

    def _run(self) -> None:
        while not self.stopping:
            self.wake.wait(self.idle_interval_s)
            self.wake.clear()
            if self.stopping or not self.learner.inbox:
                continue
            try:
                self.learner.step()
            except Exception as error:
                self.failures += 1
                self.learner.metrics.inc("ah_learning_failures_total")
                self.learner.logger.log("learning_failed", reason=type(error).__name__)

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()
        self.thread.join(timeout=10)
