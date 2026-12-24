from dataclasses import asdict, dataclass

from .verify import signal_of


@dataclass
class OfflineReport:
    tasks: int = 0
    skipped: int = 0
    episodes: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    stopped_by: str = "corpus_exhausted"

    def to_dict(self) -> dict:
        return asdict(self)


def run_offline(runtime, tasks, labels_only: bool = False, budget=None) -> OfflineReport:
    limits, report = budget or runtime.config.stages["offline"], OfflineReport()
    for task in tasks:
        if signal_of(task.acceptance) != "semantic" or task.required_tools:
            report.skipped += 1
            continue
        for name, spent, limit in (("task_budget", report.tasks, limits["max_tasks"]), ("token_budget", report.tokens, limits["max_tokens"]), ("cost_budget", report.cost_usd, limits["max_cost_usd"])):
            if spent >= limit:
                report.stopped_by = name
                runtime.controller.step()
                return report
        episodes, tokens, cost = runtime.engine.run_offline(task, labels_only)
        report.tasks, report.episodes = report.tasks + 1, report.episodes + episodes
        report.tokens, report.cost_usd = report.tokens + tokens, report.cost_usd + cost
    runtime.controller.step()
    return report
