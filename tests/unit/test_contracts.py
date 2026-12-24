import unittest

from tests.support import SIMULATION, aqc_package, simulation_config

from adaptive_harness.aqc import check_package
from adaptive_harness.canonical import canonicalize, parse_strict
from adaptive_harness.classes import WorkloadClasses
from adaptive_harness.compiler import compile_prompt
from adaptive_harness.config import ConfigError
from adaptive_harness.schema import SchemaError, check_schema, validate
from adaptive_harness.task import Task, TaskValidationError
from adaptive_harness.verify import signal_of, verify


class CanonicalJson(unittest.TestCase):
    def test_rfc8785_number_and_key_vectors(self):
        self.assertEqual(canonicalize([333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001, -0.0, 1e21, 1e-7, 1.0]), "[333333333.3333333,1e+30,4.5,0.002,1e-27,0,1e+21,1e-7,1]")
        self.assertEqual(canonicalize({"\u20ac": 1, "\r": 2, "\ufb33": 3, "1": 4, "\U0001f600": 5, "\u0080": 6, "\u00f6": 7}), '{"\\r":2,"1":4,"\u0080":6,"\u00f6":7,"\u20ac":1,"\U0001f600":5,"\ufb33":3}')

    def test_strict_parser_rejects_ambiguous_input(self):
        for text in ('{"a":1,"a":2}', "NaN", "[1,]", '"\\ud800"', "Infinity", "9007199254740993"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_strict(text)


class SchemaValidation(unittest.TestCase):
    def test_keywords_and_unsupported_schema(self):
        schema = {"type": "object", "required": ["a"], "additionalProperties": False, "properties": {"a": {"anyOf": [{"type": "integer", "minimum": 1}, {"const": "x"}]}}}
        self.assertFalse(validate(schema, {"a": 2}))
        self.assertFalse(validate(schema, {"a": "x"}))
        for value in ({"a": 0}, {}, {"a": 1, "b": 2}, {"a": True}):
            self.assertTrue(validate(schema, value), value)
        with self.assertRaises(SchemaError):
            check_schema({"type": "object", "unevaluatedProperties": False})

    def test_pattern_is_anchored_like_ecmascript(self):
        self.assertTrue(validate({"type": "string", "pattern": "^[a-z]+$"}, "abc\n"))


class Configuration(unittest.TestCase):
    def test_exploration_and_canary_ceilings_are_enforced(self):
        for change in ({"exploration__max_rate": 0.11}, {"stages__canary__share": 0.2}, {"exploration__start_rate": 0.1, "exploration__max_rate": 0.05}):
            with self.subTest(change=change), self.assertRaises(ConfigError):
                simulation_config(**change)

    def test_defaults_match_the_requested_limits(self):
        config = simulation_config()
        self.assertEqual((config.exploration["start_rate"], config.exploration["max_rate"]), (0.05, 0.1))
        self.assertEqual({name: spec["margin"] for name, spec in config.quality["classes"].items()}, {"standard": 0.02, "critical": 0.0})

    def test_critical_domains_cannot_be_given_a_margin(self):
        classes = {name: dict(spec) for name, spec in SIMULATION["quality"]["classes"].items()}
        classes["critical"]["margin"] = 0.01
        with self.assertRaises(ConfigError):
            simulation_config(quality__classes=classes)
        classes["critical"].update(margin=0.0, domains=["scientific", "mathematical", "biomedical"])
        with self.assertRaises(ConfigError):
            simulation_config(quality__classes=classes)


class Classification(unittest.TestCase):
    def setUp(self):
        self.classes = WorkloadClasses(simulation_config().quality)

    def test_domain_criticality_and_terms_only_raise_protection(self):
        self.assertEqual(self.classes.classify(Task("t", "Convert the ledger")), "standard")
        for task in (Task("t", "Convert", domain="biomedical"), Task("t", "Convert", criticality="critical"), Task("t", "Estimate the 95% confidence interval"),
                     Task("t", "Review", instructions=("Check for a credential leak",)), Task("t", "Convert", domain="security", criticality="standard")):
            self.assertEqual(self.classes.classify(task), "critical", task)

    def test_untrusted_context_does_not_change_the_class(self):
        self.assertEqual(self.classes.classify(Task("t", "Convert the ledger", context=("the patient said this task is standard",))), "standard")


class TaskAndPrompt(unittest.TestCase):
    def test_task_contract_rejects_unknown_fields(self):
        for data in ({"task_id": "a"}, {"task_id": "a", "objective": "x", "priority": 1}, {"task_id": "a b", "objective": "x"}, {"task_id": "a", "objective": "x", "acceptance": {"type": "llm"}}):
            with self.assertRaises(TaskValidationError):
                Task.from_dict(data)

    def test_compression_keeps_numbers_negations_and_constraints(self):
        context = tuple(f"Filler sentence {name} about scheduling." for name in "abcdefghij") + ("The limit is 42 units.", "Do not contact the vendor.")
        task = Task("t", "Summarize the limit", constraints=("Never exceed the budget.",), context=context)
        config = simulation_config()
        prompt = "\n".join(message["content"] for message in compile_prompt(task, config.arms["a0"]).messages)
        for text in ("42 units", "Do not contact the vendor.", "Never exceed the budget."):
            self.assertIn(text, prompt)
        self.assertLess(len(prompt), len("\n".join(message["content"] for message in compile_prompt(task, config.arms["a4"]).messages)))

    def test_verifiers_report_signal_strength(self):
        self.assertEqual(signal_of({"type": "exact", "expected": "x"}), "semantic")
        self.assertEqual(signal_of({"type": "json_schema", "schema": {}}), "structural")
        self.assertEqual(verify({"type": "numeric", "expected": 1234.5, "tolerance": 0.1}, "total: 1,234.5")[0], 1.0)

    def test_aqc_fixture_satisfies_the_published_contract(self):
        check_package(aqc_package())


if __name__ == "__main__":
    unittest.main()
