"""Shared primitives: structured errors, exact numbers, strict and canonical JSON."""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
import re
from typing import Any, Union

ExactNumber = Union[int, str, Decimal, Fraction]

# Length and exponent caps stop a short literal such as "1e999999999" from
# expanding into a gigabyte integer.
_DECIMAL = re.compile(r"[+-]?[0-9]{1,400}(\.[0-9]{1,400})?([eE][+-]?[0-9]{1,3})?")
_RATIO = re.compile(r"[+-]?[0-9]{1,400}/[0-9]{1,400}")
_MAX_TEXT_BITS = 8192


class HarnessError(ValueError):
    """Structured failure. Raised explicitly, so `python3 -O` cannot remove it."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise HarnessError(code, message)


def to_fraction(value: ExactNumber, name: str = "value") -> Fraction:
    """Convert to an exact rational. Binary floats are refused, not rounded."""
    if isinstance(value, bool):
        raise HarnessError("NOT_A_NUMBER", f"{name} must be a number, not a boolean")
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, float):
        raise HarnessError("FLOAT_FORBIDDEN", f"{name} is a binary float; pass a string, int or Fraction")
    if not isinstance(value, (str, Decimal)):
        raise HarnessError("NOT_A_NUMBER", f"{name} has unsupported type {type(value).__name__}")
    text = str(value)
    if _DECIMAL.fullmatch(text):
        return Fraction(text)
    if _RATIO.fullmatch(text):
        numerator, denominator = text.split("/")
        require(int(denominator) != 0, "NOT_A_NUMBER", f"{name} has a zero denominator")
        return Fraction(int(numerator), int(denominator))
    raise HarnessError("NOT_A_NUMBER", f"{name} is not a bounded decimal or ratio: {text[:60]!r}")


def fraction_text(value: Fraction) -> str:
    """Exact text, or a digest when the integers are too long to print."""
    if max(value.numerator.bit_length(), value.denominator.bit_length()) <= _MAX_TEXT_BITS:
        return str(value)
    raw = f"{value.numerator:x}/{value.denominator:x}".encode("ascii")
    return "sha256-of-hex-ratio:" + hashlib.sha256(raw).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in pairs:
        require(key not in result, "DUPLICATE_KEY", f"duplicate JSON key {key[:60]!r}")
        result[key] = item
    return result


def _reject_constant(text: str) -> Any:
    raise HarnessError("NON_FINITE_JSON", f"JSON constant {text} is not allowed")


def _finite_float(text: str) -> float:
    value = float(text)
    require(math.isfinite(value), "NON_FINITE_JSON", f"number overflows: {text[:60]}")
    return value


def _exact_literal(text: str) -> Fraction:
    return to_fraction(text, "JSON number")


def parse_strict_json(raw: bytes, *, exact: bool = False) -> Any:
    """Parse UTF-8 JSON, refusing duplicate keys, NaN and infinities.

    With ``exact=True`` a literal such as ``0.1`` becomes ``Fraction(1, 10)``.
    """
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_exact_literal if exact else _finite_float,
        )
    except HarnessError:
        raise
    except RecursionError:
        raise HarnessError("INVALID_JSON", "JSON is nested too deeply") from None
    except ValueError as exc:
        raise HarnessError("INVALID_JSON", str(exc)[:200]) from None


def canonical_json(payload: Any) -> str:
    """Deterministic text: sorted keys, ASCII, trailing newline."""
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
