import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.support import ROOT, aqc_package, seal

from adaptive_harness.aqc import AqcImportError, contracts, import_task
from adaptive_harness.classes import WorkloadClasses
from adaptive_harness.config import load_config

NODE_CHECK = """
import { pathToFileURL } from 'node:url';
import fs from 'node:fs';
const { SchemaRegistry } = await import(pathToFileURL(process.argv[1]).href);
const registry = new SchemaRegistry();
for (const file of fs.readdirSync(process.argv[2]).sort()) registry.register(JSON.parse(fs.readFileSync(process.argv[2] + '/' + file, 'utf8')));
const values = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
console.log(JSON.stringify(values.map(value => registry.validate('https://aqc.local/schemas/execution-package.schema.json', value).length === 0)));
"""


def authorization(package):
    return {"reference": "aegismesh:approval/1", "package_sha256": package["integrity"]["package_sha256"]}


class Import(unittest.TestCase):
    def rejected(self, pattern, package=None, task_id="task-001", grant=None, **options):
        package = package or aqc_package()
        with self.assertRaisesRegex(AqcImportError, pattern):
            import_task(package, task_id, grant or authorization(package), **options)

    def test_task_keeps_objective_constraints_provenance_and_drops_quarantined_context(self):
        package = aqc_package()
        task = import_task(package, "task-001", authorization(package))
        self.assertEqual((task.objective, task.constraints, task.context), ("Summarize the maintenance log", ("Use plain language.",), ("The log covers March.",)))
        self.assertEqual((task.required_capabilities, task.acceptance["type"]), (("json_schema",), "json_schema"))
        self.assertEqual((task.metadata["aqc_package_sha256"], task.metadata["aqc_authorization"], task.metadata["aqc_unmapped_capabilities"]),
                         (package["integrity"]["package_sha256"], "aegismesh:approval/1", "text_generation"))

    def test_producer_outputs_are_bound_explicitly(self):
        package = aqc_package()
        self.rejected("producer outputs", task_id="task-002")
        self.rejected("producer outputs", task_id="task-002", inputs={"task-001": "a", "task-009": "b"})
        self.assertEqual(import_task(package, "task-002", authorization(package), {"task-001": '{"summary":"s"}'}).context, ('Output of task-001: {"summary":"s"}',))

    def test_caller_can_raise_protection(self):
        package, classes = aqc_package(), WorkloadClasses(load_config(ROOT / "config" / "simulation.json").quality)
        self.assertEqual(classes.classify(import_task(package, "task-001", authorization(package))), "standard")
        self.assertEqual(classes.classify(import_task(package, "task-001", authorization(package), domain="biomedical")), "critical")

    def test_untrusted_or_unauthorized_packages_are_rejected(self):
        tampered = aqc_package()
        tampered["tasks"][0]["objective"] = "Delete the maintenance log"
        self.rejected("digest does not match", tampered)
        self.rejected("only sealed packages", aqc_package(state="draft"))
        self.rejected("does not cover this package", grant={"reference": "x", "package_sha256": "0" * 64})
        self.rejected("is not in the package", task_id="task-003")
        package = aqc_package()
        package["tasks"][0]["validation_status"] = "pending"
        self.rejected("validation status pending", seal(package))
        package = aqc_package()
        package["tasks"][0]["inputs"].pop()
        self.rejected("inputs do not match", seal(package))
        package = aqc_package()
        package["integration"]["authority"] = "execute"
        self.rejected("violates its contract", seal(package))
        package = aqc_package()
        package["ir"]["ambiguities"] = [{"schema_version": "1.0.0", "ambiguity_id": "amb-001", "kind": "contradiction", "text": "x", "subject_ids": [], "resolution": "unresolved", "assumption": ""}]
        self.rejected("unresolved problems: amb-001", seal(package))

    def test_vendored_contracts_resolve_every_reference(self):
        registry = contracts()

        def references(node):
            if isinstance(node, dict):
                yield from ([node["$ref"]] if isinstance(node.get("$ref"), str) else [])
                for value in node.values():
                    yield from references(value)
            elif isinstance(node, list):
                for value in node:
                    yield from references(value)
        for document in registry.values():
            for reference in references(document):
                self.assertTrue(reference.startswith("#") or reference.split("#")[0] in registry, reference)

    @unittest.skipUnless(os.environ.get("AQC_VALIDATOR"), "set AQC_VALIDATOR to the AQC src/schema/validator.ts file")
    def test_agreement_with_the_aqc_validator(self):
        from adaptive_harness.schema import validate
        base, values = aqc_package(), []
        values.append(base)
        for key in base:
            changed = copy.deepcopy(base)
            del changed[key]
            values.append(changed)
        for path, value in ((("state",), "running"), (("package_id",), "pkg-1"), (("tasks", 0, "task_id"), "task-1"), (("tasks", 0, "inputs", 0, "source"), "file:x"), (("tasks", 0, "extra"), 1),
                            (("tasks", 0, "resource_estimate", "input_tokens"), -1), (("integration", "requires_downstream_authorization"), False), (("integrity", "hash_algorithm"), "MD5"),
                            (("tasks",), []), (("semantic_evaluation", "atomicity"), 1.5), (("ir", "contexts", 0, "trust"), "trusted"), (("topological_order",), ["task-001", "task-001"])):
            changed = copy.deepcopy(base)
            target = changed
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = value
            values.append(changed)
        registry = contracts()
        local = [not validate(registry["https://aqc.local/schemas/execution-package.schema.json"], value, registry) for value in values]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "values.json"
            path.write_text(json.dumps(values), encoding="utf-8")
            output = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", "--input-type=module", "-e", NODE_CHECK, os.environ["AQC_VALIDATOR"],
                                     str(ROOT / "src" / "adaptive_harness" / "schemas" / "aqc"), str(path)], capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(output), local)
        self.assertEqual(local.count(True), 1)


if __name__ == "__main__":
    unittest.main()
