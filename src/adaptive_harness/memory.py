class RecoveryMemory:
    def __init__(self, store, config):
        self.store = store
        self.rank = {arm_id: index for index, arm_id in enumerate(config.recovery["prior_order"])}

    def first(self, candidates):
        return min(candidates, key=self.rank.__getitem__)


def lesson_text(message: str) -> str:
    return f"A previous attempt at a similar task failed its acceptance check: {message[:200]}."
