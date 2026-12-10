"""Assertions for structured output and tool calls: ``json_path``, ``tool_called``,
``no_tool_call`` and ``tool_args``."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from promptcheck.assertions.base import (
    AssertionContext,
    AssertionResult,
    AssertionSpec,
    register_assertion,
)
from promptcheck.assertions.builtin import extract_json_text
from promptcheck.jsonpath import find, parse_path
from promptcheck.types import ToolCall

MATCHERS = ("equals", "in", "regex", "approx", "exists")
TOOL_MODES = ("any", "all", "exact", "ordered")
_MISSING = object()


# --------------------------------------------------------------------------- matching helpers


def loose_equal(actual: Any, expected: Any) -> bool:
    """Equality that tolerates the string/number mismatch common with CSV datasets.

    ``5 == "5"``, ``True == "true"`` and ``2.0 == 2`` all hold; containers compare strictly.
    """
    if actual == expected and type(actual) is not bool and type(expected) is not bool:
        return True
    if isinstance(actual, bool) or isinstance(expected, bool):
        if isinstance(actual, bool) and isinstance(expected, bool):
            return actual is expected
        other = expected if isinstance(actual, bool) else actual
        flag = actual if isinstance(actual, bool) else expected
        return isinstance(other, str) and other.strip().lower() == str(flag).lower()
    if isinstance(expected, str) and isinstance(actual, (int, float)):
        return _number(expected) == actual
    if isinstance(actual, str) and isinstance(expected, (int, float)):
        return _number(actual) == expected
    return False


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _show(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else repr(value)
    return text if len(text) <= 80 else text[:79] + "…"


def match_value(actual: Any, spec: AssertionSpec) -> str | None:
    """Apply the spec's matcher to one value; return a failure description or ``None``."""
    if spec.option("equals", _MISSING) is not _MISSING:
        expected = spec.option("equals")
        return None if loose_equal(actual, expected) else f"{_show(actual)} != {_show(expected)}"
    if spec.option("in", _MISSING) is not _MISSING:
        options = spec.option("in")
        if any(loose_equal(actual, option) for option in options):
            return None
        return f"{_show(actual)} is not one of {_show(options)}"
    if spec.option("regex", _MISSING) is not _MISSING:
        text = actual if isinstance(actual, str) else json.dumps(actual, ensure_ascii=False)
        flags = re.IGNORECASE if spec.option("ignore_case", False) else 0
        pattern = str(spec.option("regex"))
        return None if re.search(pattern, text, flags) else f"{_show(actual)} !~ /{pattern}/"
    approx = spec.option("approx")
    number = _number(actual)
    target = float(approx["value"])
    tolerance = float(approx.get("tolerance", 1e-9))
    if number is None or math.isnan(number):
        return f"{_show(actual)} is not a number"
    if abs(number - target) <= tolerance:
        return None
    return f"{number:g} is not within ±{tolerance:g} of {target:g}"


def check_path(document: Any, spec: AssertionSpec, label: str) -> str | None:
    """Evaluate ``path`` + matcher against ``document``; return a failure message or ``None``."""
    path = str(spec.option("path"))
    matches = find(document, path)
    if spec.option("exists", _MISSING) is not _MISSING:
        should_exist = bool(spec.option("exists"))
        if bool(matches) == should_exist:
            return None
        return f"{path} {'not found' if should_exist else 'exists'} in {label}"
    if not matches:
        return f"{path} not found in {label}"
    for value in matches:
        problem = match_value(value, spec)
        if problem is not None:
            return f"{path}: {problem}"
    return None


# --------------------------------------------------------------------------- validators


def _validate_matcher(spec: AssertionSpec) -> None:
    path = spec.option("path")
    if not isinstance(path, str):
        raise ValueError(f"'{spec.type}' needs 'path', a JSONPath such as $.route")
    parse_path(path)
    given = [m for m in MATCHERS if spec.option(m, _MISSING) is not _MISSING]
    if len(given) != 1:
        raise ValueError(f"'{spec.type}' needs exactly one of: {', '.join(MATCHERS)}")
    matcher = given[0]
    value = spec.option(matcher)
    if matcher == "in" and not isinstance(value, list):
        raise ValueError(f"'{spec.type}' 'in' must be a list")
    if matcher == "regex":
        try:
            re.compile(str(value))
        except re.error as exc:
            raise ValueError(f"'{spec.type}' regex is invalid: {exc}") from None
    if matcher == "exists" and not isinstance(value, bool):
        raise ValueError(f"'{spec.type}' 'exists' must be true or false")
    if matcher == "approx":
        if not isinstance(value, dict) or _number(value.get("value")) is None:
            raise ValueError(
                f"'{spec.type}' 'approx' needs {{value: <number>, tolerance: <number>}}"
            )
        tolerance = _number(value.get("tolerance", 0))
        if tolerance is None or tolerance < 0:
            raise ValueError(f"'{spec.type}' approx tolerance must be a number >= 0")


def _validate_json_path(spec: AssertionSpec) -> None:
    _validate_matcher(spec)


def _validate_tool_called(spec: AssertionSpec) -> None:
    value = spec.value
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise ValueError("'tool_called' needs 'value': a tool name or a list of names")
    if spec.option("mode", "any") not in TOOL_MODES:
        raise ValueError(f"'tool_called' mode must be one of: {', '.join(TOOL_MODES)}")


def _validate_no_tool_call(spec: AssertionSpec) -> None:
    if spec.value is not None:
        raise ValueError("'no_tool_call' does not take a 'value'")


def _validate_tool_args(spec: AssertionSpec) -> None:
    tool = spec.option("tool")
    if not isinstance(tool, str) or not tool:
        raise ValueError("'tool_args' needs 'tool': the name of the called tool")
    _validate_matcher(spec)


# --------------------------------------------------------------------------- assertions


def _tool_calls(ctx: AssertionContext) -> list[ToolCall] | None:
    return None if ctx.response is None else list(ctx.response.tool_calls)


@register_assertion("json_path", validator=_validate_json_path)
def json_path(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """A JSONPath in the (fence-stripped) JSON output matches equals/in/regex/approx/exists."""
    try:
        document = json.loads(extract_json_text(output))
    except json.JSONDecodeError as exc:
        return AssertionResult(type=spec.type, passed=False, message=f"invalid JSON: {exc}")
    problem = check_path(document, spec, "output")
    return AssertionResult(type=spec.type, passed=problem is None, message=problem or "")


@register_assertion("tool_called", validator=_validate_tool_called)
def tool_called(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """The model called the named tool(s); ``mode``: any (default), all, exact or ordered."""
    calls = _tool_calls(ctx)
    if calls is None:
        return AssertionResult(type=spec.type, passed=False, message="no response to inspect")
    wanted = [spec.value] if isinstance(spec.value, str) else list(spec.value)
    called = [c.name for c in calls]
    mode = spec.option("mode", "any")
    if mode == "any":
        passed = any(name in called for name in wanted)
    elif mode == "all":
        passed = all(name in called for name in wanted)
    elif mode == "exact":
        passed = set(called) == set(wanted)
    else:  # ordered: wanted names appear in this order (other calls may sit in between)
        remaining = iter(called)
        passed = all(any(name == c for c in remaining) for name in wanted)
    if passed:
        return AssertionResult(type=spec.type, passed=True)
    return AssertionResult(
        type=spec.type,
        passed=False,
        message=f"expected {mode} of {wanted}, called {called or 'no tools'}",
    )


@register_assertion("no_tool_call", validator=_validate_no_tool_call)
def no_tool_call(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """The model answered without calling any tool."""
    calls = _tool_calls(ctx)
    if calls is None:
        return AssertionResult(type=spec.type, passed=False, message="no response to inspect")
    if not calls:
        return AssertionResult(type=spec.type, passed=True)
    names = ", ".join(c.name for c in calls)
    return AssertionResult(
        type=spec.type, passed=False, message=f"unexpected tool call(s): {names}"
    )


@register_assertion("tool_args", validator=_validate_tool_args)
def tool_args(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """A JSONPath in the arguments of a call to ``tool`` matches; any call to it may satisfy it."""
    calls = _tool_calls(ctx)
    if calls is None:
        return AssertionResult(type=spec.type, passed=False, message="no response to inspect")
    tool = str(spec.option("tool"))
    matching = [c for c in calls if c.name == tool]
    if not matching:
        called = [c.name for c in calls] or "no tools"
        return AssertionResult(
            type=spec.type, passed=False, message=f"{tool} was not called (called: {called})"
        )
    problems = []
    for call in matching:
        problem = check_path(call.arguments, spec, f"{tool} arguments")
        if problem is None:
            return AssertionResult(type=spec.type, passed=True)
        problems.append(problem)
    return AssertionResult(type=spec.type, passed=False, message="; ".join(problems))
