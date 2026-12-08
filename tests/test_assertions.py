from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from promptcheck.assertions import (
    AssertionContext,
    AssertionResult,
    AssertionSpec,
    available_assertions,
    evaluate_assertion,
    get_assertion,
    register_assertion,
    unregister_assertion,
)
from promptcheck.assertions.builtin import extract_json_text


async def check(type_: str, output: str, value: Any = None, **extra: Any) -> AssertionResult:
    spec = AssertionSpec(type=type_, value=value, **extra)
    validator = get_assertion(type_).validator
    if validator is not None:
        validator(spec)
    return await evaluate_assertion(spec, output, AssertionContext(latency_ms=120.0))


@pytest.mark.parametrize(
    ("type_", "output", "value", "passed"),
    [
        ("contains", "Hello World", "World", True),
        ("contains", "Hello World", "world", False),
        ("contains", "Hello World", ["Hello", "World"], True),
        ("contains", "Hello World", ["Hello", "Mars"], False),
        ("icontains", "Hello World", "WORLD", True),
        ("icontains", "Hello World", ["hello", "mars"], False),
        ("not_contains", "Hello World", "Mars", True),
        ("not_contains", "Hello World", ["Mars", "World"], False),
        ("equals", "  billing \n", "billing", True),
        ("equals", "billing.", "billing", False),
        ("starts_with", "  Yes, sure", "Yes", True),
        ("starts_with", "No", "Yes", False),
        ("regex", "order #12345", r"#\d{5}", True),
        ("regex", "order #12", r"#\d{5}", False),
        ("min_length", "  abcd  ", 4, True),
        ("min_length", "abc", 4, False),
        ("max_length", "abc", 3, True),
        ("max_length", "abcd", 3, False),
        ("latency_ms_max", "x", 500, True),
        ("latency_ms_max", "x", 100, False),
        ("json_valid", '{"a": 1}', None, True),
        ("json_valid", '```json\n{"a": 1}\n```', None, True),
        ("json_valid", "{a: 1}", None, False),
    ],
)
async def test_builtin_assertions(type_: str, output: str, value: Any, passed: bool) -> None:
    result = await check(type_, output, value)
    assert result.passed is passed
    assert result.type == type_
    if not passed:
        assert result.message


async def test_equals_strip_false() -> None:
    assert not (await check("equals", " a ", "a", strip=False)).passed
    assert (await check("equals", " a ", " a ", strip=False)).passed


async def test_regex_ignore_case() -> None:
    assert (await check("regex", "BILLING", "^billing$", ignore_case=True)).passed


async def test_latency_not_measured() -> None:
    spec = AssertionSpec(type="latency_ms_max", value=10)
    result = await evaluate_assertion(spec, "x", AssertionContext())
    assert not result.passed
    assert "not measured" in result.message


def test_failure_messages_are_readable() -> None:
    import asyncio

    result = asyncio.run(check("contains", "The weather is nice " * 10, "refund"))
    assert "missing ['refund']" in result.message
    assert "…" in result.message  # long outputs are truncated


@pytest.mark.parametrize(
    ("type_", "value"),
    [
        ("contains", None),
        ("contains", ""),
        ("contains", ["ok", 3]),
        ("icontains", []),
        ("equals", 5),
        ("starts_with", None),
        ("regex", "(unclosed"),
        ("regex", ""),
        ("min_length", "10"),
        ("max_length", True),
        ("max_length", -1),
        ("latency_ms_max", 0),
        ("latency_ms_max", "fast"),
        ("json_valid", "yes"),
    ],
)
def test_validators_reject_bad_values(type_: str, value: Any) -> None:
    validator = get_assertion(type_).validator
    assert validator is not None
    with pytest.raises(ValueError, match=type_):
        validator(AssertionSpec(type=type_, value=value))


def test_extract_json_text() -> None:
    assert extract_json_text('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json_text("```\n[1]\n```") == "[1]"
    assert extract_json_text('  {"a": 1} ') == '{"a": 1}'


def test_spec_option_reads_fields_and_extras() -> None:
    spec = AssertionSpec(type="x", value=1, threshold=3, custom="y")
    assert spec.option("value") == 1
    assert spec.option("threshold") == 3
    assert spec.option("custom") == "y"
    assert spec.option("missing", "d") == "d"


@pytest.fixture
def temp_assertions() -> Iterator[list[str]]:
    names: list[str] = []
    yield names
    for name in names:
        unregister_assertion(name)


async def test_register_custom_sync_and_async(temp_assertions: list[str]) -> None:
    temp_assertions.extend(["word_count_max", "async_check"])

    @register_assertion("word_count_max")
    def word_count_max(output: str, spec: AssertionSpec, ctx: AssertionContext) -> bool:
        """At most N words."""
        return len(output.split()) <= int(spec.value)

    @register_assertion("async_check")
    async def async_check(
        output: str, spec: AssertionSpec, ctx: AssertionContext
    ) -> AssertionResult:
        return AssertionResult(type=spec.type, passed=ctx.provider_id == "p", message="ctx")

    assert available_assertions()["word_count_max"].description == "At most N words."
    ok = await evaluate_assertion(
        AssertionSpec(type="word_count_max", value=2), "two words", AssertionContext()
    )
    bad = await evaluate_assertion(
        AssertionSpec(type="word_count_max", value=2), "three words here", AssertionContext()
    )
    assert ok.passed
    assert not bad.passed
    assert bad.message == "custom assertion failed"
    result = await evaluate_assertion(
        AssertionSpec(type="async_check"), "", AssertionContext(provider_id="p")
    )
    assert result.passed


def test_register_duplicate_requires_override(temp_assertions: list[str]) -> None:
    temp_assertions.append("dupe")

    @register_assertion("dupe")
    def first(output: str, spec: AssertionSpec, ctx: AssertionContext) -> bool:
        return True

    # re-registering the same function is a no-op
    register_assertion("dupe")(first)

    def second(output: str, spec: AssertionSpec, ctx: AssertionContext) -> bool:
        return False

    with pytest.raises(ValueError, match="already registered"):
        register_assertion("dupe")(second)
    register_assertion("dupe", override=True)(second)
    assert get_assertion("dupe").fn is second


def test_register_uses_function_name(temp_assertions: list[str]) -> None:
    temp_assertions.append("my_named_check")

    @register_assertion()
    def my_named_check(output: str, spec: AssertionSpec, ctx: AssertionContext) -> bool:
        return True

    assert get_assertion("my_named_check").description == ""


async def test_exceptions_and_bad_returns_become_failures(temp_assertions: list[str]) -> None:
    temp_assertions.extend(["explodes", "returns_str"])

    @register_assertion("explodes")
    def explodes(output: str, spec: AssertionSpec, ctx: AssertionContext) -> bool:
        raise RuntimeError("kaboom")

    @register_assertion("returns_str")
    def returns_str(output: str, spec: AssertionSpec, ctx: AssertionContext) -> Any:
        return "yes"

    boom = await evaluate_assertion(AssertionSpec(type="explodes"), "", AssertionContext())
    assert not boom.passed
    assert "RuntimeError: kaboom" in boom.message
    weird = await evaluate_assertion(AssertionSpec(type="returns_str"), "", AssertionContext())
    assert not weird.passed
    assert "expected AssertionResult or bool" in weird.message


async def test_unknown_type_at_evaluation() -> None:
    result = await evaluate_assertion(AssertionSpec(type="nope"), "", AssertionContext())
    assert not result.passed
    assert "unknown assertion type" in result.message
