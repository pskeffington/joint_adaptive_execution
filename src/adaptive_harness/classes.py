import re

CRITICAL_DOMAINS = frozenset({"scientific", "mathematical", "biomedical", "security"})


class WorkloadClasses:
    def __init__(self, quality: dict):
        self.margins = {name: spec["margin"] for name, spec in quality["classes"].items()}
        self.default = quality["default_class"]
        self.by_domain = {domain: name for name, spec in quality["classes"].items() for domain in spec["domains"]}
        self.protected = min(self.margins, key=self.margins.get)
        self.patterns = {
            name: re.compile(r"\b(?:" + "|".join(re.escape(term) for term in sorted(spec["terms"], key=len, reverse=True)) + r")\b")
            for name, spec in quality["classes"].items() if spec["terms"]
        }

    def classify(self, task) -> str:
        matches = {self.by_domain.get(task.domain, self.default)}
        if task.criticality == "critical":
            matches.add(self.protected)
        text = " ".join((task.objective, *task.instructions, *task.constraints)).lower()
        matches.update(name for name, pattern in self.patterns.items() if pattern.search(text))
        return min(matches, key=lambda name: (self.margins[name], name))
