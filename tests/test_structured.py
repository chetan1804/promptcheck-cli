"""Structured output and tool calling: JSONPath, the structured assertions, tools and
response_format in config, provider parsing, the cache and the reports."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from promptcheck.assertions import AssertionContext, AssertionSpec, evaluate_assertion
from promptcheck.assertions.base import render_spec, spec_is_templated
from promptcheck.assertions.structured import loose_equal
from promptcheck.cache import ResponseCache, cache_key
from promptcheck.config import ProviderConfig, parse_suite
from promptcheck.errors import ConfigError
from promptcheck.jsonpath import WILDCARD, find, parse_path
from promptcheck.providers import CompletionRequest, build_provider
from promptcheck.report.html import render_html
from promptcheck.report.table import render_table
from promptcheck.results import CaseResult
from promptcheck.runner import run_suite
from promptcheck.types import CompletionResponse, ToolCall, Usage
from tests.helpers import FakeServer

# --------------------------------------------------------------------------- jsonpath


@pytest.mark.parametrize(
    ("path", "steps"),
    [
        ("$", []),
        ("$.a.b", ["a", "b"]),
        ("a.b", ["a", "b"]),
        ("$['a b'][0]", ["a b", 0]),
        ('["x"][-1]', ["x", -1]),
        ("$.items[*].id", ["items", WILDCARD, "id"]),
        ("$.*", [WILDCARD]),
    ],
)
def test_parse_path(path: str, steps: list[Any]) -> None:
    assert parse_path(path) == steps


@pytest.mark.parametrize("path", ["", "  ", "$..a", "$[?(@.x)]", "$.a[1:2]"])
def test_parse_path_rejects_unsupported_syntax(path: str) -> None:
    with pytest.raises(ValueError, match="JSONPath"):
        parse_path(path)


def test_find() -> None:
    doc = {"items": [{"id": 1}, {"id": 2}, {"name": "x"}], "m": {"a": 1, "b": 2}}
    assert find(doc, "$.items[*].id") == [1, 2]
    assert find(doc, "$.items[-1].name") == ["x"]
    assert find(doc, "$.items[5]") == []
    assert find(doc, "$.m.*") == [1, 2]
    assert find(doc, "$.missing.deeper") == []
    assert find(doc, "$") == [doc]
    assert find("scalar", "$.*") == []
    assert find(doc, ["m", "a"]) == [1]


@pytest.mark.parametrize(
    ("actual", "expected", "equal"),
    [
        (5, "5", True),
        ("5", 5, True),
        (2.0, 2, True),
        (True, "true", True),
        ("False", False, True),
        (True, True, True),
        (True, 1, False),
        (1, True, False),
        ("abc", 5, False),
        ([1], [1], True),
        ({"a": 1}, {"a": "1"}, False),
        (None, None, True),
    ],
)
def test_loose_equal(actual: Any, expected: Any, equal: bool) -> None:
    assert loose_equal(actual, expected) is equal


# --------------------------------------------------------------------------- assertions


def _spec(**data: Any) -> AssertionSpec:
    return AssertionSpec.model_validate(data)


def _ctx(*calls: ToolCall) -> AssertionContext:
    return AssertionContext(
        response=CompletionResponse(text="", latency_ms=1, tool_calls=list(calls))
    )


async def _check(output: str, ctx: AssertionContext | None = None, **spec: Any) -> tuple[bool, str]:
    result = await evaluate_assertion(_spec(**spec), output, ctx or AssertionContext())
    return result.passed, result.message


DOC = json.dumps({"route": "budget", "amount": "12.50", "items": [{"ok": True}, {"ok": True}]})


@pytest.mark.parametrize(
    ("spec", "passed"),
    [
        ({"path": "$.route", "equals": "budget"}, True),
        ({"path": "route", "equals": "chat"}, False),
        ({"path": "$.amount", "equals": 12.5}, True),
        ({"path": "$.route", "in": ["budget", "chat"]}, True),
        ({"path": "$.route", "in": ["chat"]}, False),
        ({"path": "$.route", "regex": "^bud"}, True),
        ({"path": "$.route", "regex": "^BUD", "ignore_case": True}, True),
        ({"path": "$.route", "regex": "^BUD"}, False),
        ({"path": "$.items", "regex": "ok"}, True),
        ({"path": "$.amount", "approx": {"value": 12.4, "tolerance": 0.2}}, True),
        ({"path": "$.amount", "approx": {"value": 12}}, False),
        ({"path": "$.route", "approx": {"value": 1}}, False),
        ({"path": "$.route", "exists": True}, True),
        ({"path": "$.nope", "exists": True}, False),
        ({"path": "$.nope", "exists": False}, True),
        ({"path": "$.route", "exists": False}, False),
        ({"path": "$.nope", "equals": 1}, False),
        ({"path": "$.items[*].ok", "equals": True}, True),
    ],
)
async def test_json_path(spec: dict[str, Any], passed: bool) -> None:
    ok, message = await _check(DOC, type="json_path", **spec)
    assert ok is passed, message
    if not passed:
        assert message


async def test_json_path_messages_and_fences() -> None:
    assert await _check(
        "```json\n" + DOC + "\n```", type="json_path", path="$.route", equals="budget"
    ) == (True, "")
    ok, message = await _check("not json", type="json_path", path="$.a", exists=True)
    assert not ok
    assert message.startswith("invalid JSON")
    ok, message = await _check(DOC, type="json_path", path="$.route", equals="chat")
    assert message == "$.route: 'budget' != 'chat'"
    ok, message = await _check(DOC, type="json_path", path="$.nope", equals=1)
    assert message == "$.nope not found in output"
    long = json.dumps({"a": "x" * 200})
    ok, message = await _check(long, type="json_path", path="$.a", equals="y")
    assert "…" in message


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ("{type: json_path, equals: 1}", "needs 'path'"),
        ("{type: json_path, path: '$..a', equals: 1}", "unsupported JSONPath"),
        ("{type: json_path, path: $.a}", "exactly one of"),
        ("{type: json_path, path: $.a, equals: 1, exists: true}", "exactly one of"),
        ("{type: json_path, path: $.a, in: x}", "'in' must be a list"),
        ("{type: json_path, path: $.a, regex: '('}", "regex is invalid"),
        ("{type: json_path, path: $.a, exists: yes-please}", "'exists' must be true or false"),
        ("{type: json_path, path: $.a, approx: 3}", "'approx' needs"),
        ("{type: json_path, path: $.a, approx: {value: 1, tolerance: -1}}", "tolerance must be"),
        ("{type: tool_called}", "needs 'value'"),
        ("{type: tool_called, value: [x, 3]}", "needs 'value'"),
        ("{type: tool_called, value: x, mode: some}", "mode must be one of"),
        ("{type: no_tool_call, value: x}", "does not take a 'value'"),
        ("{type: tool_args, path: $.a, equals: 1}", "needs 'tool'"),
        ("{type: tool_args, tool: t, path: $.a}", "exactly one of"),
    ],
)
def test_structured_validators(entry: str, error: str) -> None:
    text = f"prompts: {{p: {{template: hi}}}}\ntests:\n  - assert: [{entry}]\n"
    with pytest.raises(ConfigError, match=error.replace("(", r"\(").replace("'", "'")):
        parse_suite(text)


def test_templated_assertion_options_skip_validation_until_rendered() -> None:
    suite = parse_suite(
        "prompts: {p: {template: hi}}\n"
        "tests:\n"
        "  - expected: budget\n"
        "    assert: [{type: json_path, path: $.route, equals: '{{ expected }}'}]\n"
    )
    spec = suite.tests[0].assertions[0]
    assert spec_is_templated(spec)
    rendered = render_spec(spec, {"expected": "budget"})
    assert rendered.option("equals") == "budget"
    with pytest.raises(ValueError, match="exactly one of"):
        render_spec(_spec(type="json_path", path="$.a", equals="{{ x }}", exists=True), {"x": 1})


A = ToolCall(name="search", arguments={"q": "rent", "limit": 5})
B = ToolCall(name="budget", arguments={"month": "2026-01"})


@pytest.mark.parametrize(
    ("calls", "value", "mode", "passed"),
    [
        ((A,), "search", "any", True),
        ((A,), ["budget", "search"], "any", True),
        ((A,), "budget", "any", False),
        ((A, B), ["search", "budget"], "all", True),
        ((A,), ["search", "budget"], "all", False),
        ((A, B), ["budget", "search"], "exact", True),
        ((A, B, A), ["search", "budget"], "exact", True),
        ((A, B), ["search"], "exact", False),
        ((A, B), ["search", "budget"], "ordered", True),
        ((B, A), ["search", "budget"], "ordered", False),
        ((A, A, B), ["search", "budget"], "ordered", True),
        ((), "search", "any", False),
    ],
)
async def test_tool_called(
    calls: tuple[ToolCall, ...], value: Any, mode: str, passed: bool
) -> None:
    ok, message = await _check("", _ctx(*calls), type="tool_called", value=value, mode=mode)
    assert ok is passed
    if not passed:
        assert message.startswith(f"expected {mode} of")


async def test_tool_assertions_need_a_response() -> None:
    for spec in (
        {"type": "tool_called", "value": "x"},
        {"type": "no_tool_call"},
        {"type": "tool_args", "tool": "x", "path": "$.a", "exists": True},
    ):
        assert await _check("", **spec) == (False, "no response to inspect")


async def test_no_tool_call() -> None:
    assert await _check("hi", _ctx(), type="no_tool_call") == (True, "")
    assert await _check("", _ctx(A, B), type="no_tool_call") == (
        False,
        "unexpected tool call(s): search, budget",
    )


async def test_tool_args() -> None:
    second = ToolCall(name="search", arguments={"q": "food", "limit": "5"})
    ctx = _ctx(A, second)
    assert (await _check("", ctx, type="tool_args", tool="search", path="$.q", equals="food"))[0]
    assert (await _check("", ctx, type="tool_args", tool="search", path="limit", equals=5))[0]
    ok, message = await _check("", ctx, type="tool_args", tool="search", path="$.q", equals="tax")
    assert not ok
    assert message == "$.q: 'rent' != 'tax'; $.q: 'food' != 'tax'"
    ok, message = await _check("", ctx, type="tool_args", tool="budget", path="$.a", exists=True)
    assert message == "budget was not called (called: ['search', 'search'])"
    ok, message = await _check("", _ctx(), type="tool_args", tool="budget", path="$.a", exists=True)
    assert message == "budget was not called (called: no tools)"


# --------------------------------------------------------------------------- types


def test_tool_call_parse() -> None:
    assert ToolCall.parse(id=None, name="f", arguments='{"a": 1}').arguments == {"a": 1}
    assert ToolCall.parse(id="c", name="f", arguments={"a": 1}).raw_arguments == '{"a": 1}'
    broken = ToolCall.parse(id=None, name="f", arguments="{oops")
    assert broken.arguments == {}
    assert broken.raw_arguments == "{oops"
    assert ToolCall.parse(id=None, name="f", arguments="[1]").arguments == {"value": [1]}
    assert ToolCall.parse(id=None, name="f", arguments=None).arguments == {}
    assert A.summary() == 'search({"q": "rent", "limit": 5})'


def test_usage_from_mapping() -> None:
    assert Usage.from_mapping(None) is None
    assert Usage.from_mapping({"prompt_tokens": 0}) is None
    usage = Usage.from_mapping({"prompt_tokens": 3, "completion_tokens": 2})
    assert usage is not None
    assert usage.total_tokens == 5

    class Obj:
        prompt_tokens = 1
        completion_tokens = 1
        total_tokens = 2

    assert Usage.from_mapping(Obj()) == Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)


# --------------------------------------------------------------------------- config


def _prompt(text: str, base_dir: Path | None = None) -> Any:
    suite = parse_suite(f"prompts:\n  p:\n{text}\ntests: [{{}}]\n", base_dir=base_dir or ".")
    return suite.get_prompt("p")


def test_response_format_forms() -> None:
    assert _prompt("    template: hi\n    response_format: json_object").response_format == {
        "type": "json_object"
    }
    schema = _prompt(
        "    template: hi\n"
        "    response_format:\n"
        "      json_schema: {schema: {type: object}, strict: true}"
    ).response_format
    assert schema == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": {"type": "object"}, "strict": True},
    }
    raw = {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}
    text = "    template: hi\n    response_format: " + json.dumps(raw)
    assert _prompt(text).response_format == raw


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("yaml", "response_format must be"),
        ("{json_schema: {name: x}}", "needs a 'schema' mapping"),
        ("{json_schema: {schema: {}, extra: 1}}", "unknown response_format.json_schema key"),
        ("{json_schema: {schema: {type: 12}}}", "not a valid JSON Schema"),
    ],
)
def test_response_format_errors(value: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        _prompt(f"    template: hi\n    response_format: {value}")


def test_provider_response_format() -> None:
    config = ProviderConfig(id="m", type="mock", response_format="json_object")
    assert config.response_format == {"type": "json_object"}


def test_tools_shorthand_and_tool_choice() -> None:
    prompt = _prompt(
        "    template: hi\n"
        "    tools:\n"
        "      - {name: search, parameters: {type: object}}\n"
        "      - {type: function, function: {name: budget}}\n"
        "    tool_choice: search"
    )
    assert prompt.tools == [
        {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "budget"}},
    ]
    assert prompt.tool_choice == {"type": "function", "function": {"name": "search"}}
    assert (
        _prompt("    template: hi\n    tools: [{name: a}]\n    tool_choice: required").tool_choice
        == "required"
    )


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("tools: {name: a}", r"tools \(line 4\): Input should be a valid list"),
        ("tools: [3]", r"tools\[0\] \(line 4\): Input should be a valid dictionary"),
        ("tools: [{description: x}]", r"tools\[0\] needs a function 'name'"),
        ("tools: [{name: a, parameters: 3}]", "parameters must be a JSON Schema mapping"),
        ("tool_choice: auto", "'tool_choice' needs 'tools' or 'tools_file'"),
        ("tools: [{name: a}]\n    tool_choice: b", "tool_choice 'b' is not one of the tools: a"),
        ("tools: [{name: a}]\n    tool_choice: 3", "tool_choice must be"),
    ],
)
def test_tools_errors(text: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        _prompt(f"    template: hi\n    {text}")


def test_tools_file(tmp_path: Path) -> None:
    (tmp_path / "tools.yaml").write_text("tools:\n  - {name: search}\n", encoding="utf-8")
    (tmp_path / "tools.json").write_text('[{"name": "budget"}]', encoding="utf-8")
    (tmp_path / "bad.yaml").write_text("tools: 3\n", encoding="utf-8")
    assert _prompt("    template: hi\n    tools_file: tools.yaml", tmp_path).tools[0][
        "function"
    ] == {"name": "search"}
    assert _prompt("    template: hi\n    tools_file: tools.json", tmp_path).tools[0][
        "function"
    ] == {"name": "budget"}
    with pytest.raises(ConfigError, match=r"tools file 'bad\.yaml' must be a list"):
        _prompt("    template: hi\n    tools_file: bad.yaml", tmp_path)
    with pytest.raises(ConfigError, match="cannot read tools file"):
        _prompt("    template: hi\n    tools_file: none.yaml", tmp_path)
    with pytest.raises(ConfigError, match="at most one of 'tools' or 'tools_file'"):
        _prompt("    template: hi\n    tools: [{name: a}]\n    tools_file: tools.yaml", tmp_path)


# --------------------------------------------------------------------------- providers


async def test_mock_rule_tool_calls_and_usage() -> None:
    config = ProviderConfig.model_validate(
        {
            "id": "m",
            "type": "mock",
            "responses": [
                {
                    "match": "rent",
                    "tool_calls": [
                        {"name": "search", "arguments": {"q": "rent"}},
                        {"name": "budget", "arguments": '{"m": 1}', "id": "x"},
                    ],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                }
            ],
        }
    )
    provider = build_provider(config)
    response = await provider.complete(
        CompletionRequest([{"role": "user", "content": "pay rent"}], temperature=0, max_tokens=5)
    )
    assert response.text == ""
    assert [(c.id, c.name, c.arguments) for c in response.tool_calls] == [
        ("call_0", "search", {"q": "rent"}),
        ("x", "budget", {"m": 1}),
    ]
    assert response.usage == Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6)


async def test_openai_compat_sends_tools_and_parses_calls() -> None:
    def reply(body: dict[str, Any]) -> httpx.Response:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q": "x"}'},
                },
                {"id": "c2", "type": "function", "function": {"arguments": "{}"}},
            ],
        }
        usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    server = FakeServer(reply=reply)
    config = ProviderConfig(id="o", model="m", base_url="http://fake/v1", options={"seed": 1})
    provider = build_provider(config, transport=server.transport)
    tools = [{"type": "function", "function": {"name": "search"}}]
    request = provider.build_request(
        [{"role": "user", "content": "hi"}],
        tools=tools,
        tool_choice="auto",
        response_format={"type": "json_object"},
    )
    response = await provider.complete(request)
    await provider.aclose()
    body = server.bodies[0]
    assert body["tools"] == tools
    assert body["tool_choice"] == "auto"
    assert body["response_format"] == {"type": "json_object"}
    assert body["seed"] == 1
    assert response.text == ""
    assert [c.name for c in response.tool_calls] == ["search"]
    assert response.tool_calls[0].arguments == {"q": "x"}
    assert response.usage is not None
    assert response.usage.total_tokens == 10


# --------------------------------------------------------------------------- cache


def test_cache_key_covers_tools_and_images() -> None:
    identity = {"type": "mock", "base_url": None, "model": ""}
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    plain = cache_key(identity, messages, temperature=0)
    with_tools = cache_key(identity, messages, temperature=0, tools=[{"name": "a"}])
    with_format = cache_key(
        identity, messages, temperature=0, response_format={"type": "json_object"}
    )
    assert len({plain, with_tools, with_format}) == 3

    def image(data: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                ],
            }
        ]

    assert cache_key(identity, image("AAAA")) == cache_key(identity, image("AAAA"))
    assert cache_key(identity, image("AAAA")) != cache_key(identity, image("BBBB"))


TOOL_SUITE = """
prompts:
  agent:
    template: "{{ question }}"
    tools: [{name: search, parameters: {type: object}}, {name: budget}]
    response_format: json_object
providers:
  - id: fake
    model: m
    base_url: http://fake/v1
tests:
  - description: rent
    vars: {question: how much rent}
    assert:
      - {type: tool_called, value: search}
      - {type: tool_args, tool: search, path: $.q, equals: rent}
  - description: chat
    vars: {question: hello}
    expected: hi
    assert:
      - {type: no_tool_call}
      - {type: json_path, path: $.reply, equals: "{{ expected }}"}
      - {type: json_path, path: $.reply, equals: "{{ missing }}"}
"""


def _tool_reply(body: dict[str, Any]) -> httpx.Response:
    question = body["messages"][-1]["content"]
    if "rent" in question:
        calls = [
            {
                "id": "c",
                "type": "function",
                "function": {"name": "search", "arguments": '{"q": "rent"}'},
            }
        ]
        message: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": calls}
    else:
        message = {"role": "assistant", "content": '{"reply": "hi"}'}
    usage = {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})


def test_runner_end_to_end_with_tools_and_cache(
    write_suite: Callable[..., Path], tmp_path: Path
) -> None:
    server = FakeServer(reply=_tool_reply)
    path = write_suite(TOOL_SUITE)
    cache = ResponseCache(tmp_path / "cache")
    first = run_suite(path, cache=cache, transport=server.transport)
    rent, chat = first.results
    assert rent.passed
    assert rent.tool_calls[0].name == "search"
    assert rent.usage == Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10)
    assert rent.display_output == '→ search({"q": "rent"})'
    assert [a.passed for a in chat.assertions] == [True, True, False]
    assert chat.assertions[2].message.startswith("cannot render assertion options:")
    assert chat.display_output == '{"reply": "hi"}'
    assert server.bodies[0]["response_format"] == {"type": "json_object"}
    assert len(server.bodies[0]["tools"]) == 2

    second = run_suite(path, cache=cache, transport=server.transport)
    assert len(server.requests) == 2
    cached = second.results[0]
    assert cached.cached
    assert cached.tool_calls == rent.tool_calls
    assert cached.usage == rent.usage

    data = json.loads(first.model_dump_json())["results"][0]
    assert data["tool_calls"][0]["name"] == "search"
    assert data["usage"]["total_tokens"] == 10
    assert "tool_calls" not in json.loads(first.model_dump_json())["results"][1]

    html = render_html(first)
    assert "search({&#34;q&#34;: &#34;rent&#34;})" in html

    console = Console(file=io.StringIO(), width=200, color_system=None)
    render_table(second, console, show_passed=False)
    assert "cannot render assertion options" in console.file.getvalue()  # type: ignore[attr-defined]


def test_provider_response_format_overrides_prompt(write_suite: Callable[..., Path]) -> None:
    server = FakeServer(reply=_tool_reply)
    suite = TOOL_SUITE.replace(
        "    base_url: http://fake/v1", "    base_url: http://fake/v1\n    response_format: text"
    )
    run_suite(write_suite(suite), cache=False, transport=server.transport)
    assert server.bodies[0]["response_format"] == {"type": "text"}


def test_table_shows_tool_calls_for_failing_case_without_output() -> None:
    result = CaseResult(
        prompt="p",
        provider="m",
        test_index=0,
        description="d",
        output="",
        tool_calls=[A],
        assertions=[{"type": "no_tool_call", "passed": False, "message": "unexpected"}],  # type: ignore[list-item]
    )
    from promptcheck.report.table import _details

    assert _details(result) == 'no_tool_call: unexpected\n→ search({"q": "rent", "limit": 5})'
