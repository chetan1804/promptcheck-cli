"""v0.2.0: provider registry, provider options, and the LiteLLM provider (with a fake litellm)."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from promptcheck import load_suite, run_suite
from promptcheck.config import ProviderConfig, parse_suite
from promptcheck.errors import ConfigError, ProviderError
from promptcheck.providers import (
    CompletionRequest,
    CompletionResponse,
    Provider,
    available_providers,
    build_provider,
    get_provider_type,
    register_provider,
    unregister_provider,
)
from promptcheck.providers.litellm_provider import LiteLLMProvider, map_error, parse_response
from tests.helpers import FakeServer, chat_response

REQUEST = CompletionRequest([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=5)


def test_builtin_types_registered() -> None:
    assert {"openai_compat", "mock", "litellm"} <= set(available_providers())
    assert get_provider_type("mock").__name__ == "MockProvider"
    with pytest.raises(KeyError, match="unknown provider type 'nope'"):
        get_provider_type("nope")


def test_unknown_type_in_suite_lists_known_types() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_suite("prompts: {p: x}\nproviders: [{id: a, type: gateway}]\ntests: [{}]\n")
    (issue,) = exc.value.issues
    assert issue.location == "providers[0].type"
    assert "unknown provider type 'gateway'" in issue.message
    assert "litellm" in issue.message


def test_litellm_requires_model() -> None:
    with pytest.raises(ConfigError, match="'model' is required for litellm providers"):
        parse_suite("prompts: {p: x}\nproviders: [{id: a, type: litellm}]\ntests: [{}]\n")


@pytest.fixture
def temp_provider() -> Iterator[list[str]]:
    names: list[str] = []
    yield names
    for name in names:
        unregister_provider(name)


def test_register_validation_and_override(temp_provider: list[str]) -> None:
    temp_provider.append("dummy")

    @register_provider("dummy")
    class Dummy(Provider):
        async def complete(self, request: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(text="d", latency_ms=0)

    register_provider("dummy")(Dummy)  # same class again is fine

    class Other(Dummy):
        pass

    with pytest.raises(ValueError, match="already registered"):
        register_provider("dummy")(Other)
    register_provider("dummy", override=True)(Other)
    assert get_provider_type("dummy") is Other
    with pytest.raises(TypeError, match="not a subclass"):
        register_provider("bad")(int)  # type: ignore[type-var]
    with pytest.raises(ValueError, match="must not be empty"):
        register_provider("")


def test_plugin_registers_a_provider_with_options(tmp_path: Path) -> None:
    (tmp_path / "gateway.py").write_text(
        """
from promptcheck.providers import CompletionResponse, Provider, register_provider


@register_provider("finpilot_gateway", override=True)
class Gateway(Provider):
    requires_model = True

    @classmethod
    def validate_config(cls, config):
        super().validate_config(config)
        if "route" not in config.options:
            raise ValueError("options.route is required")

    async def complete(self, request):
        prefix = self.options["route"]
        return CompletionResponse(text=f"{prefix}:{request.messages[-1]['content']}", latency_ms=1)
""",
        encoding="utf-8",
    )
    suite_yaml = tmp_path / "s.yaml"
    suite_yaml.write_text(
        """
plugins: [gateway.py]
prompts: {p: "Q {{ q }}"}
providers:
  - {id: gw, type: finpilot_gateway, model: internal, options: {route: fast}}
tests:
  - vars: {q: one}
    assert: [{type: equals, value: "fast:Q one"}]
""",
        encoding="utf-8",
    )
    try:
        assert run_suite(load_suite(suite_yaml), cache=False).ok
        bad = suite_yaml.read_text(encoding="utf-8").replace(
            "options: {route: fast}", "options: {}"
        )
        suite_yaml.write_text(bad, encoding="utf-8")
        with pytest.raises(ConfigError, match=r"options\.route is required"):
            load_suite(suite_yaml)
    finally:
        unregister_provider("finpilot_gateway")


async def test_openai_compat_options_are_added_to_the_body() -> None:
    server = FakeServer(reply=lambda body: chat_response("ok"))
    config = ProviderConfig(
        id="o", model="m", base_url="http://fake/v1", options={"top_p": 0.5, "seed": 7}
    )
    provider = build_provider(config, transport=server.transport)
    await provider.complete(REQUEST)
    assert server.bodies[0]["top_p"] == 0.5
    assert server.bodies[0]["seed"] == 7
    assert provider.cache_identity()["options"] == {"top_p": 0.5, "seed": 7}
    assert provider.options == {"top_p": 0.5, "seed": 7}


# ----------------------------------------------------------------------------- litellm


class FakeLiteLLMError(Exception):
    def __init__(self, message: str = "boom", status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _error_class(name: str, base: type[Exception] = FakeLiteLLMError) -> type[Exception]:
    return type(name, (base,), {})


class FakeMessage:
    def __init__(self, content: str | None, tool_calls: list[Any] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


class FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, id: str, name: str, arguments: str) -> None:
        self.id = id
        self.function = FakeFunction(name, arguments)


class FakeModelResponse:
    def __init__(self, message: FakeMessage, cost: float | None = 0.0012) -> None:
        self.choices = [types.SimpleNamespace(message=message)]
        self.usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14)
        self.model = "ollama/qwen2.5"
        self._hidden_params = {"response_cost": cost}


@pytest.fixture
def fake_litellm(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    calls: list[dict[str, Any]] = []
    state = types.SimpleNamespace(calls=calls, raise_exc=None, response=None)

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if state.raise_exc is not None:
            raise state.raise_exc
        if state.response is not None:
            return state.response
        return FakeModelResponse(FakeMessage(f"echo {kwargs['messages'][-1]['content']}"))

    module = types.ModuleType("litellm")
    module.acompletion = acompletion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", module)
    return state


def _litellm_provider(**kwargs: Any) -> LiteLLMProvider:
    provider = build_provider(ProviderConfig(id="l", type="litellm", **kwargs))
    assert isinstance(provider, LiteLLMProvider)
    return provider


async def test_litellm_completion_kwargs_and_parsing(
    fake_litellm: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PC_LITELLM_KEY", "sk-test")
    provider = _litellm_provider(
        model="bedrock/anthropic.claude-3-haiku",
        base_url="http://gateway:4000",
        api_key_env="PC_LITELLM_KEY",
        headers={"X-Team": "finpilot"},
        options={"aws_region_name": "eu-west-1", "num_retries": 0},
        timeout=12,
    )
    request = CompletionRequest(
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=5,
        tools=[{"type": "function", "function": {"name": "f"}}],
        tool_choice="auto",
        response_format={"type": "json_object"},
    )
    response = await provider.complete(request)
    assert response.text == "echo hi"
    assert response.usage is not None
    assert response.usage.total_tokens == 14
    assert response.cost_usd == pytest.approx(0.0012)
    assert response.raw == {"model": "ollama/qwen2.5"}
    (kwargs,) = fake_litellm.calls
    assert kwargs == {
        "model": "bedrock/anthropic.claude-3-haiku",
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": 12,
        "temperature": 0.0,
        "max_tokens": 5,
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "auto",
        "response_format": {"type": "json_object"},
        "api_base": "http://gateway:4000",
        "api_key": "sk-test",
        "extra_headers": {"X-Team": "finpilot"},
        "aws_region_name": "eu-west-1",
        "num_retries": 0,
    }
    assert provider.cache_identity()["base_url"] == "http://gateway:4000"


async def test_litellm_defaults_do_not_send_api_base(fake_litellm: types.SimpleNamespace) -> None:
    provider = _litellm_provider(model="ollama/qwen2.5:7b-instruct", temperature=None)
    await provider.complete(CompletionRequest([{"role": "user", "content": "x"}]))
    kwargs = fake_litellm.calls[0]
    assert "api_base" not in kwargs
    assert "temperature" not in kwargs
    assert "max_tokens" not in kwargs
    assert provider.cache_identity()["base_url"] is None


async def test_litellm_tool_calls(fake_litellm: types.SimpleNamespace) -> None:
    fake_litellm.response = FakeModelResponse(
        FakeMessage(None, [FakeToolCall("call_1", "get_balance", '{"account": "savings"}')]),
        cost=None,
    )
    response = await _litellm_provider(model="groq/llama").complete(REQUEST)
    assert response.text == ""
    assert response.cost_usd is None
    (call,) = response.tool_calls
    assert (call.id, call.name, call.arguments) == ("call_1", "get_balance", {"account": "savings"})


def test_litellm_missing_api_key(
    fake_litellm: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PC_NOPE", raising=False)
    with pytest.raises(ProviderError, match="PC_NOPE is not set"):
        _litellm_provider(model="m", api_key_env="PC_NOPE")


def test_litellm_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(ProviderError, match=r"promptcheck-cli\[litellm\]"):
        _litellm_provider(model="m")


@pytest.mark.parametrize(
    ("exc", "retryable", "status"),
    [
        (_error_class("RateLimitError")("slow", 429), True, 429),
        (_error_class("ServiceUnavailableError")("down", 503), True, 503),
        (_error_class("Timeout")("t"), True, None),
        (_error_class("APIConnectionError")("conn"), True, None),
        (_error_class("AuthenticationError")("key", 401), False, 401),
        (
            _error_class("ContextWindowExceededError", _error_class("BadRequestError"))("big", 400),
            False,
            400,
        ),
        (_error_class("SomethingNew")("x", 502), True, 502),
        (_error_class("SomethingNew")("x", 418), False, 418),
        (TimeoutError(), True, None),
        (httpx.ConnectError("refused"), True, None),
        (ValueError(""), False, None),
    ],
)
def test_map_error(exc: BaseException, retryable: bool, status: int | None) -> None:
    error = map_error(exc, "l")
    assert error.retryable is retryable
    assert error.status_code == status
    assert error.args[0].startswith(f"provider 'l': {type(exc).__name__}:")


async def test_litellm_errors_retry_through_runner(fake_litellm: types.SimpleNamespace) -> None:
    fake_litellm.raise_exc = _error_class("RateLimitError")("slow", 429)
    suite = parse_suite(
        "prompts: {p: hi}\nproviders: [{id: l, type: litellm, model: m}]\ntests: [{}]\n"
    )
    from promptcheck.runner import RetryPolicy, run_suite_async

    async def no_sleep(_: float) -> None:
        return None

    result = await run_suite_async(
        suite, cache=False, retry=RetryPolicy(max_retries=2), sleep=no_sleep
    )
    assert "gave up after 3 attempts" in (result.results[0].error or "")
    assert len(fake_litellm.calls) == 3


def test_parse_response_rejects_garbage() -> None:
    with pytest.raises(ProviderError, match="unexpected LiteLLM response"):
        parse_response({"choices": []}, 1.0, "l")
    parsed = parse_response({"choices": [{"message": {"content": "hi"}}]}, 1.0, "l")
    assert parsed.text == "hi"
    assert parsed.usage is None
