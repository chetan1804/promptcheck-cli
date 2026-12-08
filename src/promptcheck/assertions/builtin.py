"""Built-in deterministic assertions."""

from __future__ import annotations

import json
import re

from promptcheck.assertions.base import (
    AssertionContext,
    AssertionResult,
    AssertionSpec,
    register_assertion,
)

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(?P<body>.*?)\n?\s*```\s*$", re.DOTALL)


def extract_json_text(output: str) -> str:
    """Return ``output`` without a surrounding Markdown code fence (```json ... ```), stripped."""
    match = _FENCE_RE.match(output)
    return (match.group("body") if match else output).strip()


def _preview(text: str, limit: int = 80) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# --------------------------------------------------------------------------- validators


def _require_str_or_str_list(spec: AssertionSpec) -> None:
    value = spec.value
    if isinstance(value, str) and value:
        return
    if isinstance(value, list) and value and all(isinstance(v, str) and v for v in value):
        return
    raise ValueError(f"'{spec.type}' needs 'value': a non-empty string or list of strings")


def _require_str(spec: AssertionSpec) -> None:
    if not isinstance(spec.value, str):
        raise ValueError(f"'{spec.type}' needs 'value' to be a string")


def _require_regex(spec: AssertionSpec) -> None:
    if not isinstance(spec.value, str) or not spec.value:
        raise ValueError("'regex' needs 'value' to be a non-empty regular expression string")
    try:
        re.compile(spec.value)
    except re.error as exc:
        raise ValueError(f"'regex' value is not a valid regular expression: {exc}") from exc


def _require_non_negative_int(spec: AssertionSpec) -> None:
    if isinstance(spec.value, bool) or not isinstance(spec.value, int) or spec.value < 0:
        raise ValueError(f"'{spec.type}' needs 'value' to be a non-negative integer")


def _require_positive_number(spec: AssertionSpec) -> None:
    value = spec.value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"'{spec.type}' needs 'value' to be a positive number of milliseconds")


def _no_value(spec: AssertionSpec) -> None:
    if spec.value is not None:
        raise ValueError(f"'{spec.type}' does not take a 'value'")


def _needles(spec: AssertionSpec) -> list[str]:
    return [spec.value] if isinstance(spec.value, str) else list(spec.value)


# --------------------------------------------------------------------------- assertions


@register_assertion("contains", validator=_require_str_or_str_list)
def contains(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output contains the substring (or every substring in a list); case-sensitive."""
    missing = [n for n in _needles(spec) if n not in output]
    if missing:
        return AssertionResult(
            type=spec.type, passed=False, message=f"missing {missing!r} in {_preview(output)!r}"
        )
    return AssertionResult(type=spec.type, passed=True)


@register_assertion("icontains", validator=_require_str_or_str_list)
def icontains(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output contains the substring (or every substring in a list); case-insensitive."""
    lowered = output.lower()
    missing = [n for n in _needles(spec) if n.lower() not in lowered]
    if missing:
        return AssertionResult(
            type=spec.type,
            passed=False,
            message=f"missing {missing!r} (case-insensitive) in {_preview(output)!r}",
        )
    return AssertionResult(type=spec.type, passed=True)


@register_assertion("not_contains", validator=_require_str_or_str_list)
def not_contains(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output contains none of the given substrings; case-sensitive."""
    found = [n for n in _needles(spec) if n in output]
    if found:
        return AssertionResult(
            type=spec.type, passed=False, message=f"found forbidden {found!r} in output"
        )
    return AssertionResult(type=spec.type, passed=True)


@register_assertion("equals", validator=_require_str)
def equals(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output equals the value, ignoring surrounding whitespace (``strip: false`` keeps it)."""
    strip = bool(spec.option("strip", True))
    actual = output.strip() if strip else output
    expected = str(spec.value).strip() if strip else str(spec.value)
    if actual == expected:
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type,
        passed=False,
        message=f"expected {_preview(expected)!r}, got {_preview(actual)!r}",
    )


@register_assertion("starts_with", validator=_require_str)
def starts_with(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output (with leading whitespace removed) starts with the value."""
    if output.lstrip().startswith(str(spec.value)):
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type,
        passed=False,
        message=f"expected output to start with {spec.value!r}, got {_preview(output, 40)!r}",
    )


@register_assertion("regex", validator=_require_regex)
def regex(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output matches the regular expression (``re.search``; ``ignore_case: true`` supported)."""
    flags = re.IGNORECASE if spec.option("ignore_case", False) else 0
    if re.search(str(spec.value), output, flags):
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type,
        passed=False,
        message=f"pattern {spec.value!r} not found in {_preview(output)!r}",
    )


@register_assertion("json_valid", validator=_no_value)
def json_valid(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output parses as JSON (a surrounding Markdown code fence is ignored)."""
    try:
        json.loads(extract_json_text(output))
    except json.JSONDecodeError as exc:
        return AssertionResult(type=spec.type, passed=False, message=f"invalid JSON: {exc}")
    return AssertionResult(type=spec.type, passed=True)


@register_assertion("min_length", validator=_require_non_negative_int)
def min_length(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output has at least ``value`` characters (after stripping whitespace)."""
    length = len(output.strip())
    if length >= int(spec.value):
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type, passed=False, message=f"length {length} < minimum {spec.value}"
    )


@register_assertion("max_length", validator=_require_non_negative_int)
def max_length(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output has at most ``value`` characters (after stripping whitespace)."""
    length = len(output.strip())
    if length <= int(spec.value):
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type, passed=False, message=f"length {length} > maximum {spec.value}"
    )


@register_assertion("latency_ms_max", validator=_require_positive_number)
def latency_ms_max(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """The model answered within ``value`` ms (cached responses keep their original latency)."""
    if ctx.latency_ms is None:
        return AssertionResult(type=spec.type, passed=False, message="latency was not measured")
    if ctx.latency_ms <= float(spec.value):
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type,
        passed=False,
        message=f"latency {ctx.latency_ms:.0f} ms > maximum {spec.value} ms",
    )
