import math
from statistics import NormalDist
from typing import NamedTuple


PRIOR_OBSERVATIONS = 20.0
PRIOR_SQUARE = 0.1
PRIOR_GAIN = 0.005
BET_LIMIT = 0.75


class Estimate(NamedTuple):
    mean: float
    se: float
    count: int

    def lower(self, z: float) -> float:
        return self.mean - z * self.se

    def upper(self, z: float) -> float:
        return self.mean + z * self.se


def clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def look_quantile(alpha: float, looks: int) -> float:
    return NormalDist().inv_cdf(1.0 - alpha / looks)


def estimate(values) -> Estimate:
    count = len(values)
    if count < 2:
        return Estimate(values[0] if values else 0.0, math.inf, count)
    mean = math.fsum(values) / count
    return Estimate(mean, math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (count - 1) / count), count)


def differences(pairs, field: str) -> list:
    return [getattr(left, field) - getattr(right, field) for left, right in pairs]


def paired(pairs, field: str) -> Estimate:
    return estimate(differences(pairs, field))


def log_wealth(values, threshold: float, direction: float = 1.0) -> float:
    total, squares, wealth = PRIOR_OBSERVATIONS * max(abs(threshold), PRIOR_GAIN), PRIOR_OBSERVATIONS * PRIOR_SQUARE, 0.0
    for value in values:
        gain = direction * (value - threshold)
        wealth += math.log1p(min(BET_LIMIT, max(0.0, total / squares)) * gain)
        total, squares = total + gain, squares + gain * gain
    return wealth


def certified_loss(values, margin: float, alpha: float) -> float:
    low, high = 0.0, margin
    if log_wealth(values, -high) < math.log(1.0 / alpha):
        return 1.0
    for _ in range(12):
        middle = (low + high) / 2.0
        low, high = (low, middle) if log_wealth(values, -middle) >= math.log(1.0 / alpha) else (middle, high)
    return high


def regression_margin(pairs, field: str, tolerance: float) -> Estimate:
    return estimate([getattr(left, field) - (1.0 + tolerance) * getattr(right, field) for left, right in pairs])
