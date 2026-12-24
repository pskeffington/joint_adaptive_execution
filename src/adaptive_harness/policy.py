import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .canonical import canonical_sha256, canonicalize, parse_strict
from .config import load_schema
from .features import DIMENSION, FEATURE_VERSION
from .linalg import dot_sparse
from .schema import validate

POLICY_SCHEMA = "ah-policy/4.0.0"
NO_MEMORY = {"bins": {}, "signatures": {}}
STAGED = ("shadow", "canary")


class PolicyRejected(ValueError):
    pass


class PolicyConflict(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class PolicySnapshot:
    def __init__(self, body: dict, certificate=None):
        self.version = body["version"]
        self.parent_version = body["parent_version"]
        self.kind = body["kind"]
        self.reference_arm = body["reference_arm"]
        self.fixed_arm = body["fixed_arm"]
        self.certificate = certificate or {}
        weight = body["quality_weight"]
        self.recovery = {arm: tuple(sequence) for arm, sequence in body["recovery"].items()}
        self.theta = {
            arm: [(reward + weight * quality) / (1.0 + weight) for reward, quality in zip(value["reward"], value["quality"])]
            for arm, value in body["arms"].items()
        }
        self.recalled = [
            {key: {arm: (reward + weight * quality) / (1.0 + weight) for arm, (reward, quality) in arms.items()} for key, arms in body["memory"][level].items()}
            for level in ("bins", "signatures")
        ]

    def choose(self, view, eligible):
        if self.kind == "fixed":
            return self.fixed_arm if self.fixed_arm in eligible else None
        bins, signatures = self.recalled[0].get(view.memory_key, {}), self.recalled[1].get(view.signature, {})
        return max(eligible, key=lambda arm: dot_sparse(self.theta[arm], view.sx) + bins.get(arm, 0.0) + signatures.get(arm, 0.0))

    def sequence(self, arm) -> tuple:
        return self.recovery.get(arm, ())

    def loss_bound(self, workload_class: str) -> float:
        return self.certificate.get(workload_class, 0.0 if self.kind == "fixed" else 1.0)


@dataclass(frozen=True)
class PolicyView:
    active: PolicySnapshot
    candidate: PolicySnapshot | None = None
    stage: str = "none"
    statuses: dict = field(default_factory=dict)


def fixed_body(config, version, parent_version, arm, training, created_at) -> dict:
    return _body(config, version, parent_version, "fixed", arm, arm, 0.0, {}, training, created_at)


def contextual_body(config, version, parent_version, reference_arm, quality_weight, fitted, training, created_at, recovery=None, memory=None) -> dict:
    arms = {arm: {"reward": value["reward"], "quality": value["quality"], "n_eff": value["n_eff"]} for arm, value in fitted.items()}
    return _body(config, version, parent_version, "contextual", reference_arm, None, quality_weight, arms, training, created_at, recovery, memory)


def _body(config, version, parent_version, kind, reference_arm, fixed_arm, quality_weight, arms, training, created_at, recovery=None, memory=None) -> dict:
    return {
        "policy_schema": POLICY_SCHEMA, "version": version, "parent_version": parent_version, "kind": kind, "reference_arm": reference_arm,
        "fixed_arm": fixed_arm, "feature_version": FEATURE_VERSION, "dimension": DIMENSION, "quality_weight": float(quality_weight),
        "arm_registry_sha256": config.registry_sha256, "objective_sha256": config.objective_sha256, "quality_sha256": config.quality_sha256,
        "arms": arms, "recovery": recovery or {}, "memory": memory or NO_MEMORY, "training": training, "created_at": created_at,
    }


def policy_errors(body, config) -> list:
    errors = [str(item) for item in validate(load_schema("policy"), body)]
    if errors:
        return errors
    for name, expected in (("arm_registry", config.registry_sha256), ("objective", config.objective_sha256), ("quality", config.quality_sha256)):
        if body[f"{name}_sha256"] != expected:
            errors.append(f"policy was built for different {name} settings")
    if body["feature_version"] != FEATURE_VERSION or body["dimension"] != DIMENSION:
        errors.append("policy feature space does not match this build")
    if body["reference_arm"] not in config.arms:
        errors.append("policy reference arm is not configured")
    for arm, sequence in body["recovery"].items():
        if arm not in config.arms or not set(sequence) <= set(config.arms) - {arm} or len(set(sequence)) != len(sequence):
            errors.append("policy recovery sequences must list other configured arms at most once")
    recalled = [values for level in body["memory"].values() for arms in level.values() for arm, values in arms.items() if arm in config.arms and len(values) == 2]
    if len(recalled) != sum(len(arms) for level in body["memory"].values() for arms in level.values()) or not all(math.isfinite(value) for values in recalled for value in values):
        errors.append("policy memory must hold finite reward and quality adjustments for configured arms")
    if body["kind"] == "fixed":
        if body["fixed_arm"] not in config.arms or body["arms"] or body["recovery"] or recalled:
            errors.append("a fixed policy names one configured arm and carries no parameters")
        return errors
    if body["fixed_arm"] is not None or set(body["arms"]) != set(config.arms):
        errors.append("a contextual policy must parameterize exactly the configured arms")
    numbers = [number for value in body["arms"].values() for number in (*value["reward"], *value["quality"], value["n_eff"])]
    if any(len(value["reward"]) != DIMENSION or len(value["quality"]) != DIMENSION for value in body["arms"].values()):
        errors.append("policy parameters have the wrong dimension")
    if not all(math.isfinite(number) for number in numbers):
        errors.append("policy parameters must be finite")
    return errors


class PolicyRegistry:
    def __init__(self, store, config, now=utc_now, refresh_interval_s: float = 2.0):
        self.store = store
        self.config = config
        self.now = now
        self.refresh_interval_s = refresh_interval_s
        self.lock = threading.RLock()
        self._epoch = None
        self._checked = 0.0
        self._bootstrap()
        self.refresh(force=True)

    def _bootstrap(self) -> None:
        row = self.store.policy_with_status("active")
        if row is None:
            self._install_fixed(self.config.default_arm, None, "cold_start", {}, [])
            return
        try:
            self._load(row)
        except PolicyRejected as error:
            stale = [row] + [item for item in (self.store.policy_with_status(status) for status in STAGED) if item is not None]
            self._install_fixed(self.config.default_arm, None, f"reset: {error}"[:200], {}, [(item["version"], {"status": "incompatible"}) for item in stale])

    def _install_fixed(self, arm, parent_version, reason, detail, updates) -> int:
        body = fixed_body(self.config, self.store.next_policy_version(), parent_version, arm, {"kind": "validated_fallback" if parent_version else "initial"}, self.now())
        self._insert(body, "active", reason, "fallback_restored" if parent_version else "initialized", detail, updates)
        return body["version"]

    def _insert(self, body, status, reason, event, detail, updates=()) -> None:
        errors = policy_errors(body, self.config)
        if errors:
            raise PolicyRejected("; ".join(errors[:10]))
        self.store.policy_transition(
            updates=updates,
            insert={"version": body["version"], "parent_version": body["parent_version"], "status": status, "kind": body["kind"],
                    "body_json": canonicalize(body), "sha256": canonical_sha256(body), "reason": reason, "created_at": body["created_at"]},
            event=(body["version"], event, {"reason": reason, **detail}, self.now()),
        )

    def _load(self, row) -> PolicySnapshot:
        body = parse_strict(row["body_json"])
        errors = ["policy digest mismatch"] if canonical_sha256(body) != row["sha256"] else policy_errors(body, self.config)
        if errors:
            raise PolicyRejected("; ".join(errors[:10]))
        return PolicySnapshot(body, parse_strict(row["certificate_json"]))

    def refresh(self, force: bool = False) -> None:
        with self.lock:
            now = time.monotonic()
            if not force and now - self._checked < self.refresh_interval_s:
                return
            self._checked = now
            epoch = self.store.policy_epoch()
            if epoch == self._epoch:
                return
            active, candidate, stage = self._load(self.store.policy_with_status("active")), None, "none"
            for status in STAGED:
                row = self.store.policy_with_status(status)
                if row is not None:
                    candidate, stage = self._load(row), status
            self._view, self._epoch = PolicyView(active, candidate, stage), epoch

    def view(self) -> PolicyView:
        if time.monotonic() - self._checked >= self.refresh_interval_s:
            self.refresh()
        return self._view

    def body(self, version: int) -> dict:
        row = self.store.policy(version)
        if row is None:
            raise KeyError(version)
        return parse_strict(row["body_json"])

    def _transition(self, version, updates, event, detail) -> int:
        self.store.policy_transition(updates=updates, event=(version, event, detail, self.now()))
        self.refresh(force=True)
        return version

    def _candidate(self, stage: str) -> int:
        self.refresh(force=True)
        if self._view.stage != stage:
            raise PolicyConflict(f"no candidate is in the {stage} stage")
        return self._view.candidate.version

    def propose(self, fitted, quality_weight, training, recovery=None, memory=None) -> int:
        with self.lock:
            self.refresh(force=True)
            active = self._view.active
            return self._stage(contextual_body(self.config, self.store.next_policy_version(), active.version, active.reference_arm, quality_weight, fitted, training, self.now(), recovery, memory), "learned")

    def submit(self, body: dict, reason: str) -> int:
        with self.lock:
            self.refresh(force=True)
            active = self._view.active
            return self._stage({**body, "version": self.store.next_policy_version(), "parent_version": active.version, "reference_arm": active.reference_arm, "created_at": self.now()}, reason)

    def _stage(self, body, reason) -> int:
        if self._view.stage != "none":
            raise PolicyConflict(f"candidate {self._view.candidate.version} is already in the {self._view.stage} stage")
        self._insert(body, "shadow", reason, "shadow_started", {"incumbent": self._view.active.version})
        self.refresh(force=True)
        return body["version"]

    def record_look(self, version: int, looks_done: int) -> None:
        self.store.update_policy(version, {"looks_done": looks_done})

    def looks_done(self, version: int) -> int:
        return self.store.policy(version)["looks_done"]

    def start_canary(self, certificate: dict, detail) -> int:
        with self.lock:
            version = self._candidate("shadow")
            return self._transition(version, [(version, {"status": "canary", "certificate_json": canonicalize(certificate)})], "canary_started", detail)

    def promote(self, detail) -> int:
        with self.lock:
            version = self._candidate("canary")
            return self._transition(version, [(self._view.active.version, {"status": "retired"}), (version, {"status": "active"})], "promoted", detail)

    def reject(self, reason: str, detail) -> int | None:
        with self.lock:
            self.refresh(force=True)
            if self._view.candidate is None:
                return None
            version = self._view.candidate.version
            return self._transition(version, [(version, {"status": "rejected"})], "rejected", {"reason": reason, **detail})

    def note(self, event: str, detail) -> None:
        self._transition(self._view.active.version, [], event, detail)

    def quarantine(self, versions, reason: str) -> list:
        with self.lock:
            changed = [version for version in versions if self.store.policy(version)["status"] == "retired"]
            if changed:
                self._transition(self._view.active.version, [(version, {"status": "quarantined"}) for version in changed], "ancestors_quarantined", {"reason": reason, "count": len(changed)})
            return changed

    def fallback(self, arm: str, reason: str, detail, quarantine_active: bool) -> int:
        with self.lock:
            self.refresh(force=True)
            updates = [(self._view.active.version, {"status": "quarantined" if quarantine_active else "retired"})]
            if self._view.candidate is not None:
                updates.append((self._view.candidate.version, {"status": "rejected"}))
            version = self._install_fixed(arm, self._view.active.version, reason, detail, updates)
            self.refresh(force=True)
            return version
