import math

from .features import DIMENSION
from .linalg import NumericalError, cholesky, condition, dot_sparse, solve_factored

TARGETS = ("reward", "quality", "first_pass", "log_latency", "log_cost")


def observation_weight(item, discount: float, position: int) -> float:
    age = position - item.seq
    if item.seq <= 0 or age < 0:
        raise NumericalError(f"observation {item.seq} is outside the recorded history ending at {position}")
    weight = item.fit_weight * discount**age
    if not 0.0 <= weight <= 1.0:
        raise NumericalError(f"observation {item.seq} has invalid weight {weight}")
    return weight


def fit_outcomes(observations, config, position: int, ridges=None) -> dict:
    learning, size = config.learning, range(DIMENSION)
    discount, priors = learning["discount"], {"reward": learning["prior_reward"], "quality": learning["prior_quality"], "first_pass": learning["prior_quality"]}
    gram = {arm: [[0.0] * DIMENSION for _ in size] for arm in config.arms}
    moments = {arm: {target: [0.0] * DIMENSION for target in TARGETS} for arm in config.arms}
    samples, seen = {arm: 0.0 for arm in config.arms}, set()
    for item in observations:
        if (item.arm, item.seq) in seen:
            raise NumericalError(f"observation {item.seq} for {item.arm} was supplied twice")
        seen.add((item.arm, item.seq))
        weight = observation_weight(item, discount, position)
        if weight == 0.0:
            continue
        rows, sums = gram[item.arm], moments[item.arm]
        samples[item.arm] += weight
        targets = [(sums[target], getattr(item, target)) for target in TARGETS]
        for i, vi in item.sx:
            weighted = weight * vi
            for vector, value in targets:
                vector[i] += weighted * value
            row = rows[i]
            for j, vj in item.sx:
                row[j] += weighted * vj
    ridge = learning["ridge_lambda"]
    pooled = cholesky([[sum(gram[arm][i][j] for arm in config.arms) + (ridge if i == j else 0.0) for j in size] for i in size])
    total, shared = sum(samples.values()), {}
    for target in TARGETS:
        combined = [sum(moments[arm][target][i] for arm in config.arms) for i in size]
        prior = priors.get(target, combined[0] / total if total > 0.0 else 0.0)
        shared[target] = solve_factored(pooled, [combined[0] + ridge * prior] + combined[1:])
    fits = {}
    for strength in ridges or (learning["arm_ridge_lambda"],):
        arm_ridge, result = [ridge] + [strength] * (DIMENSION - 1), {}
        for arm in config.arms:
            lower = cholesky([[gram[arm][i][j] + (arm_ridge[i] if i == j else 0.0) for j in size] for i in size])
            result[arm] = {"n_eff": samples[arm], "condition": condition(lower)}
            for target in TARGETS:
                result[arm][target] = solve_factored(lower, [moments[arm][target][i] + arm_ridge[i] * shared[target][i] for i in size])
        fits[strength] = result
    return fits if ridges else fits[learning["arm_ridge_lambda"]]


def consolidate(observations, fitted, shrinkage: float, minimum: int, limit: int) -> dict:
    def bounded(value):
        return min(1.0, max(0.0, value))

    bins, signatures, residuals = {}, {}, []
    for item in observations:
        residual = [getattr(item, target) - bounded(dot_sparse(fitted[item.arm][target], item.sx)) for target in ("reward", "quality")]
        entry = bins.setdefault(item.memory_key, {}).setdefault(item.arm, [0.0, 0.0, 0])
        entry[0], entry[1], entry[2] = entry[0] + residual[0], entry[1] + residual[1], entry[2] + 1
        residuals.append((item, residual))
    table = {key: {arm: [total / (count + shrinkage) for total in (reward, quality)] for arm, (reward, quality, count) in arms.items() if count >= minimum} for key, arms in bins.items()}
    for item, residual in residuals:
        adjustment = table[item.memory_key].get(item.arm, (0.0, 0.0))
        entry = signatures.setdefault(item.signature, {}).setdefault(item.arm, [0.0, 0.0, 0])
        entry[0], entry[1], entry[2] = entry[0] + residual[0] - adjustment[0], entry[1] + residual[1] - adjustment[1], entry[2] + 1
    ranked = sorted(signatures, key=lambda key: (-sum(entry[2] for entry in signatures[key].values()), key))[:limit]
    recalled = {key: {arm: [total / (count + shrinkage) for total in (reward, quality)] for arm, (reward, quality, count) in signatures[key].items() if count >= minimum} for key in ranked}
    return {"bins": {key: arms for key, arms in table.items() if arms}, "signatures": {key: arms for key, arms in recalled.items() if arms}}
