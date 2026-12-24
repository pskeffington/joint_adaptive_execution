import json
from functools import lru_cache

from .canonical import canonical_sha256
from .config import SCHEMA_DIR
from .schema import validate
from .task import Task, TaskValidationError

PACKAGE_ID = "https://aqc.local/schemas/execution-package.schema.json"
CAPABILITY_MAP = {"structured_output": "json_schema", "json_schema": "json_schema", "tool_calling": "tool_calling", "vision": "vision", "long_context": "long_context"}
MAX_CONTEXT_CHARS = 200_000


class AqcImportError(ValueError):
    pass


@lru_cache(maxsize=1)
def contracts() -> dict:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((SCHEMA_DIR / "aqc").glob("*.schema.json"))]
    return {document["$id"]: document for document in documents}


def package_digest(package: dict) -> str:
    integrity = {key: value for key, value in package["integrity"].items() if key != "package_sha256"}
    return canonical_sha256({**package, "integrity": integrity})


def check_package(package: dict) -> None:
    registry = contracts()
    violations = validate(registry[PACKAGE_ID], package, registry)
    if violations:
        raise AqcImportError("package violates its contract: " + "; ".join(str(item) for item in violations[:5]))
    if package_digest(package) != package["integrity"]["package_sha256"]:
        raise AqcImportError("package digest does not match its contents")
    if package["state"] != "sealed":
        raise AqcImportError("only sealed packages can be executed")
    failed = [item["check"] for item in package["validation"] if item["status"] == "failed"]
    unresolved = [item["ambiguity_id"] for item in package["ir"]["ambiguities"] if item["resolution"] == "unresolved"]
    if failed or unresolved:
        raise AqcImportError(f"sealed package carries unresolved problems: {', '.join((failed + unresolved)[:5])}")


def _bindings(task: dict) -> None:
    expected = sorted(
        [f"task:{item}" for item in task["dependencies"]] + [f"requirement:{item}" for item in task["source_requirement_ids"]] + [f"context:{item}" for item in task["context_refs"]]
    )
    if sorted(item["source"] for item in task["inputs"] if not item["source"].startswith("user:")) != expected:
        raise AqcImportError("task inputs do not match its producers, requirements and context")


def import_task(package: dict, task_id: str, authorization: dict, inputs=None, domain: str = "general", criticality: str = "standard") -> Task:
    check_package(package)
    digest, inputs = package["integrity"]["package_sha256"], inputs or {}
    if authorization["package_sha256"] != digest:
        raise AqcImportError("authorization does not cover this package digest")
    task = next((item for item in package["tasks"] if item["task_id"] == task_id), None)
    if task is None:
        raise AqcImportError(f"task {task_id} is not in the package")
    if task["validation_status"] != "valid":
        raise AqcImportError(f"task {task_id} has validation status {task['validation_status']}")
    _bindings(task)
    missing, extra = sorted(set(task["dependencies"]) - set(inputs)), sorted(set(inputs) - set(task["dependencies"]))
    if missing or extra:
        raise AqcImportError(f"producer outputs do not match the task: missing {missing}, unexpected {extra}")
    constraints = {item["constraint_id"]: item["text"] for item in package["ir"]["constraints"]}
    contexts = {item["context_id"]: item for item in package["ir"]["contexts"]}
    unknown = [item for item in task["constraints"] if item not in constraints] + [item for item in task["context_refs"] if item not in contexts]
    if unknown:
        raise AqcImportError(f"task references undefined objects {', '.join(unknown[:5])}")
    context = [contexts[item]["text"] for item in task["context_refs"] if contexts[item]["kind"] != "quarantined"]
    context += [f"Output of {item}: {inputs[item]}" for item in sorted(task["dependencies"])]
    if any(len(item) > MAX_CONTEXT_CHARS for item in context):
        raise AqcImportError("a context item exceeds the harness limit")
    names = task["capability_requirements"]
    unmapped = sorted(name for name in names if name not in CAPABILITY_MAP)
    data = {
        "task_id": f"{package['package_id']}:{task_id}", "objective": task["objective"], "category": task["category"], "domain": domain, "criticality": criticality,
        "instructions": task["instructions"] + [f"Acceptance criterion: {item}"[:4100] for item in task["acceptance_criteria"] if item],
        "constraints": [constraints[item] for item in task["constraints"]], "context": context, "output_schema": task["output_schema"],
        "acceptance": {"type": "json_schema", "schema": task["output_schema"]}, "required_capabilities": sorted({CAPABILITY_MAP[name] for name in names if name in CAPABILITY_MAP}),
        "metadata": {"aqc_query_id": package["query_id"], "aqc_package_id": package["package_id"], "aqc_package_sha256": digest, "aqc_task_id": task_id,
                     "aqc_authorization": authorization["reference"], "aqc_unmapped_capabilities": ",".join(unmapped)[:512]},
    }
    try:
        return Task.from_dict(data)
    except TaskValidationError as error:
        raise AqcImportError(f"task cannot be represented in the harness contract: {error}") from None
