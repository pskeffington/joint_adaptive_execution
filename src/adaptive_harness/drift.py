import math

MINIMUM_SCALE = 0.02


class DriftMonitor:
    def __init__(self, reference_tasks: int, slack: float, threshold: float):
        self.reference_tasks = reference_tasks
        self.slack = slack
        self.threshold = threshold
        self.reference = []
        self.center = 0.0
        self.scale = 0.0
        self.statistic = 0.0

    def add(self, residual: float) -> bool:
        if len(self.reference) < self.reference_tasks:
            self.reference.append(residual)
            if len(self.reference) == self.reference_tasks:
                self.center = math.fsum(self.reference) / self.reference_tasks
                spread = math.fsum((value - self.center) ** 2 for value in self.reference) / (self.reference_tasks - 1)
                self.scale = max(MINIMUM_SCALE, math.sqrt(spread))
            return False
        self.statistic = max(0.0, self.statistic + (self.center - residual) / self.scale - self.slack)
        return self.statistic > self.threshold
