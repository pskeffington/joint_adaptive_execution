from dataclasses import dataclass, field

from .config import load_schema
from .schema import check_schema, validate
from .text import short_hash, term_set
from .verify import validate_spec


class TaskValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Task:
    task_id: str
    objective: str
    category: str = "general"
    domain: str = "general"
    criticality: str = "standard"
    instructions: tuple = ()
    constraints: tuple = ()
    context: tuple = ()
    output_schema: dict | None = None
    acceptance: dict | None = None
    required_tools: tuple = ()
    required_capabilities: tuple = ()
    max_output_tokens: int | None = None
    difficulty_hint: float | None = None
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        violations = validate(load_schema("task"), data)
        if violations:
            raise TaskValidationError("; ".join(str(item) for item in violations[:10]))
        try:
            if "output_schema" in data:
                check_schema(data["output_schema"])
            if "acceptance" in data:
                validate_spec(data["acceptance"])
        except ValueError as error:
            raise TaskValidationError(str(error)) from None
        sequences = ("instructions", "constraints", "context", "required_tools", "required_capabilities")
        return cls(**{key: tuple(value) if key in sequences else value for key, value in data.items()})

    @property
    def signature(self) -> str:
        return short_hash(self.category, " ".join(sorted(term_set(self.objective))))
