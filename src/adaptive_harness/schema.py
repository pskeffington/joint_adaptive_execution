import re
from functools import lru_cache
from typing import NamedTuple

ANNOTATIONS = frozenset({
    "$schema", "$id", "$defs", "$comment", "title", "description", "examples", "default", "readOnly", "writeOnly",
    "deprecated", "format",
})
ASSERTIONS = frozenset({
    "$ref", "type", "enum", "const", "properties", "required", "additionalProperties", "propertyNames", "minProperties",
    "maxProperties", "items", "prefixItems", "minItems", "maxItems", "uniqueItems", "minLength", "maxLength", "pattern",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "anyOf", "oneOf", "allOf", "not",
})
SCHEMA_MAPS = ("properties", "$defs")
SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
SCHEMA_VALUES = ("items", "additionalProperties", "propertyNames", "not")
TYPES = frozenset({"null", "boolean", "integer", "number", "string", "array", "object"})
NON_NEGATIVE = ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties")


class SchemaError(ValueError):
    pass


class Violation(NamedTuple):
    path: tuple
    keyword: str
    message: str

    def __str__(self) -> str:
        rendered = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in self.path)
        return f"${rendered}: {self.message}"


def _anchor_strictly(source: str) -> str:
    output, index, in_class = [], 0, False
    while index < len(source):
        char = source[index]
        if char == "\\" and index + 1 < len(source):
            output.append(source[index:index + 2])
            index += 2
            continue
        if char == "[" and not in_class:
            in_class = True
        elif char == "]" and in_class:
            in_class = False
        output.append(r"\Z" if char == "$" and not in_class else char)
        index += 1
    return "".join(output)


@lru_cache(maxsize=1024)
def compile_pattern(source: str):
    try:
        return re.compile(_anchor_strictly(source), re.ASCII)
    except (re.error, OverflowError, RecursionError) as error:
        raise SchemaError(f"unsupported pattern: {error}") from None


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def json_equal(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if is_number(left) and is_number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(json_equal(left[key], right[key]) for key in left)
    return left == right


def _fingerprint(value):
    if is_number(value):
        return ("number", value)
    if isinstance(value, list):
        return ("array", tuple(_fingerprint(item) for item in value))
    if isinstance(value, dict):
        return ("object", frozenset((key, _fingerprint(item)) for key, item in value.items()))
    return (type(value).__name__, value)


def _type_matches(value, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return is_number(value) and (isinstance(value, int) or value.is_integer())
    if expected == "number":
        return is_number(value)
    return isinstance(value, {"string": str, "array": list, "object": dict}[expected])


def _check(schema, location: str) -> None:
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise SchemaError(f"{location} must be an object or boolean")
    for keyword, value in schema.items():
        if keyword not in ANNOTATIONS and keyword not in ASSERTIONS:
            raise SchemaError(f"unsupported keyword {keyword!r} at {location}")
        where = f"{location}/{keyword}"
        if keyword == "type":
            declared = value if isinstance(value, list) else [value]
            if not declared or not all(isinstance(item, str) and item in TYPES for item in declared):
                raise SchemaError(f"invalid type at {location}")
        elif keyword in SCHEMA_MAPS:
            if not isinstance(value, dict):
                raise SchemaError(f"{where} must be an object")
            for name, sub in value.items():
                _check(sub, f"{where}/{name}")
        elif keyword in SCHEMA_LISTS:
            if not isinstance(value, list) or not value:
                raise SchemaError(f"{where} must be a non-empty array")
            for index, sub in enumerate(value):
                _check(sub, f"{where}/{index}")
        elif keyword in SCHEMA_VALUES:
            _check(value, where)
        elif keyword == "required":
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise SchemaError(f"{where} must be an array of strings")
        elif keyword == "enum":
            if not isinstance(value, list) or not value:
                raise SchemaError(f"{where} must be a non-empty array")
        elif keyword == "pattern":
            if not isinstance(value, str):
                raise SchemaError(f"{where} must be a string")
            compile_pattern(value)
        elif keyword == "$ref":
            if not isinstance(value, str):
                raise SchemaError(f"{where} must be a string")
        elif keyword in NON_NEGATIVE:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SchemaError(f"{where} must be a non-negative integer")
        elif keyword == "uniqueItems":
            if not isinstance(value, bool):
                raise SchemaError(f"{where} must be a boolean")
        elif keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
            if not is_number(value) or (keyword == "multipleOf" and value <= 0):
                raise SchemaError(f"{where} must be a valid number")


def _references(schema):
    if isinstance(schema, dict):
        if isinstance(schema.get("$ref"), str):
            yield schema["$ref"]
        for keyword in SCHEMA_MAPS:
            for sub in (schema.get(keyword) or {}).values():
                yield from _references(sub)
        for keyword in SCHEMA_LISTS:
            for sub in schema.get(keyword) or []:
                yield from _references(sub)
        for keyword in SCHEMA_VALUES:
            yield from _references(schema.get(keyword))


def check_schema(schema, registry=None) -> None:
    try:
        _check(schema, "#")
        for reference in _references(schema):
            _resolve(reference, schema, registry)
    except RecursionError:
        raise SchemaError("schema is nested too deeply") from None


def uses_pattern(schema) -> bool:
    if isinstance(schema, dict):
        return "pattern" in schema or any(uses_pattern(value) for value in schema.values())
    if isinstance(schema, list):
        return any(uses_pattern(value) for value in schema)
    return False


def declared_names(schema) -> set:
    names = set()
    if isinstance(schema, dict):
        if isinstance(schema.get("properties"), dict):
            names.update(schema["properties"])
        for value in schema.values():
            names |= declared_names(value)
    elif isinstance(schema, list):
        for value in schema:
            names |= declared_names(value)
    return names


def _resolve(reference: str, root, registry):
    base, _, fragment = reference.partition("#")
    if base:
        if registry is None or base not in registry:
            raise SchemaError(f"unresolved reference {reference}")
        root = registry[base]
    node = root
    for part in [piece for piece in fragment.split("/") if piece]:
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or key not in node:
            raise SchemaError(f"unresolved reference {reference}")
        node = node[key]
    return node, root


def _validate(schema, value, root, registry, path, out) -> None:
    if schema is True:
        return
    if schema is False:
        out.append(Violation(path, "false", "value is forbidden"))
        return

    def fail(keyword, message):
        out.append(Violation(path, keyword, message))

    def matches(sub) -> bool:
        scratch = []
        _validate(sub, value, root, registry, path, scratch)
        return not scratch

    if "$ref" in schema:
        target, target_root = _resolve(schema["$ref"], root, registry)
        _validate(target, value, target_root, registry, path, out)
    if "type" in schema:
        expected = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_matches(value, item) for item in expected):
            fail("type", f"expected {'|'.join(expected)}")
            return
    if "enum" in schema and not any(json_equal(value, option) for option in schema["enum"]):
        fail("enum", "value is not in the enumeration")
    if "const" in schema and not json_equal(value, schema["const"]):
        fail("const", "value differs from the constant")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            fail("minLength", f"shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            fail("maxLength", f"longer than {schema['maxLength']}")
        if "pattern" in schema and not compile_pattern(schema["pattern"]).search(value):
            fail("pattern", "does not match the pattern")
    elif is_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            fail("minimum", f"below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            fail("maximum", f"above maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            fail("exclusiveMinimum", f"not above {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            fail("exclusiveMaximum", f"not below {schema['exclusiveMaximum']}")
        if "multipleOf" in schema:
            ratio = value / schema["multipleOf"]
            if abs(ratio - round(ratio)) > 1e-9:
                fail("multipleOf", f"not a multiple of {schema['multipleOf']}")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            fail("minItems", f"fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            fail("maxItems", f"more than {schema['maxItems']} items")
        if schema.get("uniqueItems") and len({_fingerprint(item) for item in value}) != len(value):
            fail("uniqueItems", "items are not unique")
        prefix = schema.get("prefixItems", [])
        for index, (sub, item) in enumerate(zip(prefix, value)):
            _validate(sub, item, root, registry, path + (index,), out)
        if "items" in schema:
            for index in range(len(prefix), len(value)):
                _validate(schema["items"], value[index], root, registry, path + (index,), out)
    elif isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                fail("required", f"missing property {name}")
        if len(value) < schema.get("minProperties", 0):
            fail("minProperties", f"fewer than {schema['minProperties']} properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            fail("maxProperties", f"more than {schema['maxProperties']} properties")
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if "propertyNames" in schema:
                _validate(schema["propertyNames"], key, root, registry, path + (key,), out)
            if key in properties:
                _validate(properties[key], item, root, registry, path + (key,), out)
            elif extra is False:
                fail("additionalProperties", f"unexpected property {key}")
            elif isinstance(extra, dict):
                _validate(extra, item, root, registry, path + (key,), out)
    for sub in schema.get("allOf", []):
        _validate(sub, value, root, registry, path, out)
    if "anyOf" in schema and not any(matches(sub) for sub in schema["anyOf"]):
        fail("anyOf", "no alternative matched")
    if "oneOf" in schema and sum(matches(sub) for sub in schema["oneOf"]) != 1:
        fail("oneOf", "exactly one alternative must match")
    if "not" in schema and matches(schema["not"]):
        fail("not", "value matched a forbidden schema")


def validate(schema, value, registry=None) -> list:
    violations = []
    try:
        _validate(schema, value, schema, registry, (), violations)
    except RecursionError:
        raise SchemaError("schema or value is nested too deeply") from None
    return violations
