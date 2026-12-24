import math

from .text import approx_tokens

CATEGORIES = ("research", "design", "implement", "analyze", "transform", "verify", "document", "coordinate", "explain", "general")
FEATURE_VERSION = "f2"
FEATURE_NAMES = ("bias",) + tuple(f"category_{name}" for name in CATEGORIES) + (
    "log_objective_tokens",
    "log_context_tokens",
    "has_output_schema",
    "constraint_density",
    "requires_tools",
    "has_acceptance",
    "difficulty_hint",
    "system_load",
)
DIMENSION = len(FEATURE_NAMES)


CATEGORY_OFFSET = 1
ACCEPTANCE_INDEX = FEATURE_NAMES.index("has_acceptance")
DIFFICULTY_INDEX = FEATURE_NAMES.index("difficulty_hint")
DIFFICULTY_BINS = 5


def memory_key(features) -> str:
    category = next((name for index, name in enumerate(CATEGORIES) if features[CATEGORY_OFFSET + index] == 1.0), "none")
    return f"{category}:{min(DIFFICULTY_BINS - 1, int(features[DIFFICULTY_INDEX] * DIFFICULTY_BINS))}:{int(features[ACCEPTANCE_INDEX])}"


def featurize(task, load: float = 0.0) -> list:
    objective_tokens = approx_tokens(task.objective) + sum(approx_tokens(item) for item in task.instructions)
    context_tokens = sum(approx_tokens(item) for item in task.context)
    difficulty = 0.5 if task.difficulty_hint is None else float(task.difficulty_hint)
    return [1.0] + [1.0 if task.category == name else 0.0 for name in CATEGORIES] + [
        min(1.0, math.log1p(objective_tokens) / 8.0),
        min(1.0, math.log1p(context_tokens) / 10.0),
        1.0 if task.output_schema else 0.0,
        min(1.0, len(task.constraints) / 8.0),
        1.0 if task.required_tools else 0.0,
        1.0 if task.acceptance else 0.0,
        min(1.0, max(0.0, difficulty)),
        min(1.0, max(0.0, load)),
    ]
