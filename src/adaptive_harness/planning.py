CORRECTNESS_WEIGHT = 4.0
MINIMUM_CASES = 40
CASE_LIMIT = 400
SEARCH_PASSES = 2


def _value(cases, sequence, objective) -> float:
    total = 0.0
    for opening, singles in cases:
        spent, solved = dict(opening), False
        for arm in sequence:
            single = singles[arm]
            for name in spent:
                spent[name] += single.metrics[name] or 0
            if single.passed:
                solved = True
                break
        if solved:
            total += CORRECTNESS_WEIGHT + objective.reward(1.0, spent)
    return total / len(cases)


def plan_recovery(groups, rules) -> dict:
    plan, names = {}, ("tokens_in", "tokens_out", "latency_ms", "cost_usd", "tool_calls", "memory_mib_s")
    usable = [group for group in reversed(groups) if group.verifiable and group.observed]
    for first in rules.rank:
        cases = []
        for group in usable:
            single = group.singles.get(first)
            if single is not None and single.error_class == "verification_failed" and len(group.singles) == len(rules.rank):
                cases.append(({name: single.metrics[name] or 0 for name in names}, group.singles))
                if len(cases) >= CASE_LIMIT:
                    break
        if len(cases) < MINIMUM_CASES or rules.attempts < 2:
            continue
        others = sorted((arm for arm in rules.rank if arm != first), key=rules.rank.__getitem__)
        sequence = others[: rules.attempts - 1]
        usual = best = _value(cases, sequence, rules.objective)
        for _ in range(SEARCH_PASSES):
            for position in range(len(sequence)):
                for arm in others:
                    if arm == sequence[position]:
                        continue
                    trial = list(sequence)
                    if arm in trial:
                        trial[trial.index(arm)] = trial[position]
                    trial[position] = arm
                    value = _value(cases, trial, rules.objective)
                    if value > best + 1e-9:
                        sequence, best = trial, value
        if best > usual + 1e-9:
            plan[first] = sequence
    return plan
