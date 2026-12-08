from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from promptcheck import load_suite, run_suite
from promptcheck.assertions import (
    AssertionContext,
    AssertionSpec,
    evaluate_assertion,
    get_assertion,
)
from promptcheck.assertions.llm_judge import build_judge_messages, parse_verdict
from promptcheck.config import parse_suite
from promptcheck.errors import ConfigError, ProviderError
from tests.conftest import FIXTURES
from tests.helpers import FakeServer, chat_response

SCHEMA = {
    "type": "object",
    "required": ["label"],
    "properties": {"label": {"enum": ["billing", "tech"]}, "confidence": {"type": "number"}},
}


async def _schema_check(output: str, value: Any = SCHEMA) -> tuple[bool, str]:
    spec = AssertionSpec(type="json_schema", value=value)
    validator = get_assertion("json_schema").validator
    assert validator is not None
    validator(spec)
    result = await evaluate_assertion(spec, output, AssertionContext())
    return result.passed, result.message


async def test_json_schema_pass_and_fence() -> None:
    assert (await _schema_check('{"label": "billing", "confidence": 0.9}'))[0]
    assert (await _schema_check('```json\n{"label": "tech"}\n```'))[0]


async def test_json_schema_accepts_json_string_value() -> None:
    assert (await _schema_check('{"label": "tech"}', json.dumps(SCHEMA)))[0]


async def test_json_schema_violations_are_listed() -> None:
    passed, message = await _schema_check('{"label": "sales", "confidence": "high"}')
    assert not passed
    assert "label: 'sales' is not one of" in message
    assert "confidence: 'high' is not of type 'number'" in message


async def test_json_schema_truncates_many_errors() -> None:
    schema = {"type": "object", "properties": {k: {"type": "integer"} for k in "abcde"}}
    passed, message = await _schema_check(json.dumps(dict.fromkeys("abcde", "x")), schema)
    assert not passed
    assert "(+2 more)" in message


async def test_json_schema_root_error_and_invalid_json() -> None:
    passed, message = await _schema_check("[1, 2]")
    assert "<root>" in message
    passed, message = await _schema_check("not json")
    assert not passed
    assert message.startswith("invalid JSON")


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (None, "JSON Schema object"),
        ("{not json", "not valid JSON"),
        ({"type": "nonsense"}, "not a valid JSON Schema"),
        ([1, 2], "JSON Schema object"),
    ],
)
def test_json_schema_validator(value: Any, error: str) -> None:
    validator = get_assertion("json_schema").validator
    assert validator is not None
    with pytest.raises(ValueError, match=error):
        validator(AssertionSpec(type="json_schema", value=value))


# ----------------------------------------------------------------------------- llm_judge


@pytest.mark.parametrize(
    ("reply", "score", "reason"),
    [
        ('{"score": 5, "reason": "great"}', 5.0, "great"),
        ('Sure! ```json\n{"score": "3", "reason": "ok"}\n```', 3.0, "ok"),
        ('{"score": 4.5}', 4.5, ""),
        ("Score: 2 because it rambles", 2.0, "Score: 2 because it rambles"),
        ('{"verdict": "x"} score=4', 4.0, '{"verdict": "x"} score=4'),
        ('{"score": "high"} Score: 1', 1.0, '{"score": "high"} Score: 1'),
        ("{broken json score: 3", 3.0, "{broken json score: 3"),
    ],
)
def test_parse_verdict(reply: str, score: float, reason: str) -> None:
    assert parse_verdict(reply) == (score, reason)


@pytest.mark.parametrize("reply", ["no idea", '{"score": 9}', '{"score": 0, "reason": "x"}'])
def test_parse_verdict_rejects(reply: str) -> None:
    with pytest.raises(ValueError, match="no score between 1 and 5"):
        parse_verdict(reply)


def test_judge_messages_contain_rubric_prompt_and_output() -> None:
    system, user = build_judge_messages("  Be polite. ", "Say hi", "Hello!")
    assert system["role"] == "system"
    assert "<rubric>\nBe polite.\n</rubric>" in user["content"]
    assert "<prompt>\nSay hi\n</prompt>" in user["content"]
    assert "<response>\nHello!\n</response>" in user["content"]
    assert '{"score": <integer 1-5>' in user["content"]


async def _judge(reply: str | Exception, **spec_kwargs: Any) -> Any:
    calls: list[tuple[str | None, list[dict[str, str]]]] = []

    async def judge(provider: str | None, messages: list[dict[str, str]]) -> str:
        calls.append((provider, messages))
        if isinstance(reply, Exception):
            raise reply
        return reply

    spec = AssertionSpec(type="llm_judge", **spec_kwargs)
    ctx = AssertionContext(prompt="the prompt", judge=judge, judge_threshold=4)
    return await evaluate_assertion(spec, "the output", ctx), calls


async def test_judge_pass_fail_and_threshold() -> None:
    result, calls = await _judge('{"score": 4, "reason": "fine"}', value="rubric")
    assert result.passed
    assert result.score == 4
    assert result.message == "score 4/5 (threshold 4): fine"
    assert calls[0][0] is None

    result, _ = await _judge('{"score": 3}', value="rubric")
    assert not result.passed
    assert result.message == "score 3/5 (threshold 4)"

    result, calls = await _judge('{"score": 3}', rubric="r", threshold=3, provider="other")
    assert result.passed
    assert calls[0][0] == "other"


async def test_judge_errors() -> None:
    result, _ = await _judge(ProviderError("HTTP 500"), value="r")
    assert not result.passed
    assert result.message == "judge request failed: HTTP 500"
    result, _ = await _judge("I refuse", value="r")
    assert "no score" in result.message
    no_judge = await evaluate_assertion(
        AssertionSpec(type="llm_judge", value="r"), "x", AssertionContext()
    )
    assert no_judge.message == "no judge provider available"


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({}, "needs a rubric"),
        ({"value": "  "}, "needs a rubric"),
        ({"value": "r", "threshold": 6}, "between 1 and 5"),
        ({"value": "r", "provider": 3}, "provider id"),
    ],
)
def test_judge_validator(kwargs: dict[str, Any], error: str) -> None:
    validator = get_assertion("llm_judge").validator
    assert validator is not None
    with pytest.raises(ValueError, match=error):
        validator(AssertionSpec(type="llm_judge", **kwargs))


def test_judge_provider_reference_validated() -> None:
    text = (
        "prompts: {p: x}\nproviders: [{id: m, type: mock}]\n"
        "tests: [{assert: [{type: llm_judge, value: r, provider: gpt}]}]\n"
    )
    with pytest.raises(ConfigError, match=r"tests\[0\]\.assert\[0\]\.provider 'gpt'"):
        parse_suite(text)
    defaults = (
        "prompts: {p: x}\nproviders: [{id: m, type: mock}]\n"
        "defaults: {assert: [{type: llm_judge, value: r, provider: gpt}]}\ntests: [{}]\n"
    )
    with pytest.raises(ConfigError, match=r"defaults\.assert\[0\]\.provider"):
        parse_suite(defaults)


def test_extraction_fixture_end_to_end() -> None:
    suite = load_suite(FIXTURES / "extraction.yaml")
    result = run_suite(suite, providers=["model"], cache=False)
    by_desc = {r.description: r for r in result.results}

    valid = by_desc["valid person"]
    assert valid.passed
    judge = valid.assertions[1]
    assert judge.type == "llm_judge"
    assert judge.score == 4

    wrong = by_desc["wrong age type"]
    assert not wrong.passed
    assert "age: 'fifty' is not of type 'integer'" in wrong.assertions[0].message

    strict = by_desc["strict judge fails"]
    assert [a.passed for a in strict.assertions] == [True, False, True]
    assert strict.assertions[1].message == "score 2/5 (threshold 4): too terse"


def test_judge_defaults_to_first_provider_and_uses_http(tmp_path: Any) -> None:
    def reply(body: dict[str, Any]) -> httpx.Response:
        content = body["messages"][-1]["content"]
        if "<rubric>" in content:
            return chat_response('{"score": 5, "reason": "polite"}')
        return chat_response("Hello there, friend!")

    server = FakeServer(reply=reply)
    suite = parse_suite(
        "prompts: {p: 'Greet {{who}}'}\n"
        "providers: [{id: local, base_url: 'http://fake/v1', model: m}]\n"
        "tests: [{vars: {who: me}, assert: [{type: llm_judge, value: 'Is it polite?'}]}]\n"
    )
    result = run_suite(suite, cache=False, transport=server.transport)
    assert result.ok
    assert len(server.requests) == 2
    judge_body = server.bodies[1]
    assert judge_body["messages"][0]["role"] == "system"
    assert "Is it polite?" in judge_body["messages"][1]["content"]
    assert "Hello there, friend!" in judge_body["messages"][1]["content"]
