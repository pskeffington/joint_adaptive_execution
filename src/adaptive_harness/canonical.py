import hashlib
import json
import math
from decimal import Decimal
from json.encoder import encode_basestring

MAX_SAFE_INTEGER = 2**53 - 1


def _format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("non-finite numbers are not representable")
    if value == 0:
        return "0"
    if 1e-4 <= abs(value) < 1e16:
        return str(int(value)) if value.is_integer() else repr(value)
    sign = "-" if value < 0 else ""
    _, digit_tuple, exponent = Decimal(repr(abs(value))).as_tuple()
    raw = "".join(map(str, digit_tuple))
    digits = raw.rstrip("0")
    exponent += len(raw) - len(digits)
    k = len(digits)
    n = exponent + k
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        mantissa = digits if k == 1 else digits[0] + "." + digits[1:]
        body = f"{mantissa}e{'+' if e >= 0 else '-'}{abs(e)}"
    return sign + body


def _string(value: str) -> str:
    value.encode("utf-8")
    return encode_basestring(value)


def _utf16_key(name: str) -> bytes:
    return name.encode("utf-16-be", "surrogatepass")


def canonicalize(value) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise ValueError("integer outside the IEEE-754 safe range")
        return str(value)
    if isinstance(value, float):
        return _format_float(value)
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join([canonicalize(item) for item in value]) + "]"
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("object keys must be strings")
        ordered = sorted(value) if all(map(str.isascii, value)) else sorted(value, key=_utf16_key)
        return "{" + ",".join([_string(key) + ":" + canonicalize(value[key]) for key in ordered]) + "}"
    raise TypeError(f"unsupported type {type(value).__name__}")


def sha256_hex(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(value) -> str:
    return sha256_hex(canonicalize(value))


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name} is not permitted")


def _unique_pairs(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate object key")
    return dict(pairs)


def _check(value, limit, level=0):
    if level > limit:
        raise ValueError("maximum nesting depth exceeded")
    if isinstance(value, dict):
        for key, item in value.items():
            _check(key, limit, level)
            _check(item, limit, level + 1)
    elif isinstance(value, list):
        for item in value:
            _check(item, limit, level + 1)
    elif isinstance(value, str):
        if not value.isascii():
            value.encode("utf-8")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("number is outside the representable range")
    elif isinstance(value, int) and abs(value) > MAX_SAFE_INTEGER:
        raise ValueError("integer outside the IEEE-754 safe range")


def parse_strict(text, max_depth: int = 64):
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    try:
        value = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)
        _check(value, max_depth)
    except RecursionError:
        raise ValueError("maximum nesting depth exceeded") from None
    return value
