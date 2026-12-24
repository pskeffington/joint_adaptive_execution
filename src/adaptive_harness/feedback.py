import collections
import hmac
import os
import threading
import time


class FeedbackRejected(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class FeedbackService:
    def __init__(self, config, store, controller, clock=time.monotonic):
        self.policy = config.feedback
        self.store = store
        self.controller = controller
        self.clock = clock
        self.recent = {source: collections.deque() for source in self.policy["sources"]}
        self.lock = threading.Lock()

    def _authenticate(self, source: str, token: str) -> None:
        if source not in self.policy["sources"]:
            raise FeedbackRejected(403, "unknown_source", "feedback source is not configured")
        variable = self.policy["sources"][source].get("token_env")
        if variable is None:
            return
        expected = os.environ.get(variable, "")
        if not expected or not hmac.compare_digest(expected.encode("utf-8"), token.encode("utf-8")):
            raise FeedbackRejected(403, "source_unauthorized", "feedback source credential was rejected")

    def _throttle(self, source: str) -> None:
        window, now = self.recent[source], self.clock()
        while window and now - window[0] >= 60.0:
            window.popleft()
        if len(window) >= self.policy["rate_limit_per_source_per_min"]:
            raise FeedbackRejected(429, "rate_limited", "feedback rate limit reached for this source")
        window.append(now)

    def submit(self, experience_id: str, source: str, value: float, token: str = "") -> None:
        self._authenticate(source, token)
        with self.lock:
            self._throttle(source)
            record = self.store.experience(experience_id)
            if record is None:
                raise FeedbackRejected(404, "not_found", "unknown experience")
            previous = self.store.feedback(experience_id)
            arrival = self.store.add_feedback(experience_id, source, float(value))
            if arrival is None:
                raise FeedbackRejected(409, "duplicate_feedback", "this source already rated the experience")
            self.store.complete_review(experience_id)
            self.controller.revise(record, previous + [(source, float(value))], arrival)
