import collections
import math

BETS = (0.2, 0.5, 0.8)
EQUALITY_TOLERANCE = 1e-9
STATISTIC_LIMIT = 1e6


class SequentialDetector:
    def __init__(self, reference_tasks: int, slack: float, threshold: float):
        self.reference_tasks = reference_tasks
        self.slack = slack
        self.threshold = threshold
        self.count = 0
        self.total = 0.0
        self.wealth = [0.0] * len(BETS)
        self.origins = [0] * len(BETS)

    @property
    def ready(self) -> bool:
        return self.count >= self.reference_tasks

    @property
    def center(self) -> float:
        return self.total / self.count if self.count else 0.0

    def add(self, observed: float, expected: float, position: int = 0) -> None:
        if not self.ready:
            self.count += 1
            self.total += observed - expected
            return
        gain = max(0.0, expected + min(0.0, self.center)) - observed - self.slack
        self.origins = [position if value <= 1.0 else origin for value, origin in zip(self.wealth, self.origins)]
        self.wealth = [max(1.0, value) * (1.0 + bet * gain) for value, bet in zip(self.wealth, BETS)]

    @property
    def origin(self) -> int:
        return self.origins[self.wealth.index(max(self.wealth))]

    def snapshot(self) -> list:
        return [self.count, self.total, self.wealth, self.origins]

    def restore(self, saved) -> None:
        self.count, self.total, self.wealth, self.origins = saved[0], saved[1], list(saved[2]), list(saved[3])

    @property
    def statistic(self) -> float:
        mean = sum(self.wealth) / len(self.wealth)
        return math.log(mean) if mean > 1.0 else 0.0

    @property
    def alarmed(self) -> bool:
        return self.statistic > self.threshold

    def clear(self) -> None:
        self.wealth = [0.0] * len(BETS)

    @property
    def state(self) -> str:
        return "alarmed" if self.alarmed else "active" if self.ready else "insufficient_evidence"


class WorkloadMonitor:
    def __init__(self, reference_tasks: int, window: int, threshold: float):
        self.reference_tasks = reference_tasks
        self.threshold = threshold
        self.reference = []
        self.window = collections.deque(maxlen=window)
        self.alarmed = False
        self.statistic = 0.0

    def add(self, category: str, numeric: tuple) -> None:
        if len(self.reference) < self.reference_tasks:
            self.reference.append((category, numeric))
            return
        self.window.append((category, numeric))

    def evaluate(self) -> None:
        if len(self.window) < self.window.maxlen:
            return
        self.statistic = max(self._categorical(), self._numeric())
        self.alarmed = self.statistic > self.threshold

    def snapshot(self) -> dict:
        return {"reference": self.reference, "window": list(self.window), "alarmed": self.alarmed, "statistic": self.statistic}

    def restore(self, saved) -> None:
        self.reference = [(category, tuple(numeric)) for category, numeric in saved["reference"]]
        self.window.extend((category, tuple(numeric)) for category, numeric in saved["window"])
        self.alarmed, self.statistic = saved["alarmed"], saved["statistic"]

    def _categorical(self) -> float:
        before, after = (collections.Counter(category for category, _ in sample) for sample in (self.reference, self.window))
        total, first, second = len(self.reference) + len(self.window), len(self.reference), len(self.window)
        chi = 0.0
        categories = set(before) | set(after)
        for category in categories:
            share = (before[category] + after[category]) / total
            chi += (before[category] - first * share) ** 2 / (first * share) + (after[category] - second * share) ** 2 / (second * share)
        freedom = len(categories) - 1
        if freedom == 0:
            return 0.0
        variance = 2.0 / (9.0 * freedom)
        return ((chi / freedom) ** (1.0 / 3.0) - (1.0 - variance)) / math.sqrt(variance)

    def _numeric(self) -> float:
        worst = 0.0
        for index in range(len(self.reference[0][1])):
            samples = [[numeric[index] for _, numeric in sample] for sample in (self.reference, self.window)]
            means = [math.fsum(values) / len(values) for values in samples]
            errors = [math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1) / len(values) for values, mean in zip(samples, means)]
            difference = abs(means[1] - means[0])
            if difference > EQUALITY_TOLERANCE * max(1.0, abs(means[0]), abs(means[1])):
                worst = max(worst, min(STATISTIC_LIMIT, difference / math.sqrt(sum(errors))) if sum(errors) > 0.0 else STATISTIC_LIMIT)
        return worst

    def clear(self) -> None:
        self.reference = list(self.window)
        self.window.clear()
        self.alarmed, self.statistic = False, 0.0


class FeedbackMonitor:
    def __init__(self, expected_delay_s: float, overdue_fraction: float, window: int = 200):
        self.expected_delay_s = expected_delay_s
        self.overdue_fraction = overdue_fraction
        self.window = window
        self.pending = collections.OrderedDict()
        self.lags = collections.deque(maxlen=window)
        self.settled = collections.deque(maxlen=window)
        self.fraction = 0.0

    def expect(self, experience_id: str, created_ts: float) -> None:
        self.pending[experience_id] = created_ts

    def receive(self, experience_id: str, now: float) -> None:
        created = self.pending.pop(experience_id, None)
        if created is not None:
            self.lags.append(now - created)
            self.settled.append((created, now - created <= self.expected_delay_s))

    def evaluate(self, now: float) -> bool:
        overdue = [created for created in self.pending.values() if now - created > self.expected_delay_s]
        while len(self.pending) > 50 * self.window:
            self.pending.popitem(last=False)
        recent = sorted([(created, False) for created in overdue] + list(self.settled), reverse=True)[: self.window]
        if len(recent) < self.window:
            return False
        self.fraction = sum(not timely for _, timely in recent) / len(recent)
        return self.fraction > self.overdue_fraction

    def snapshot(self) -> dict:
        return {"lags": list(self.lags), "settled": list(self.settled)}

    def restore(self, saved) -> None:
        self.lags.extend(saved["lags"])
        self.settled.extend((created, timely) for created, timely in saved["settled"])

    @property
    def median_lag(self):
        return sorted(self.lags)[len(self.lags) // 2] if self.lags else None
