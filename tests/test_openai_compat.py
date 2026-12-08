from __future__ import annotations

import httpx
import pytest

from promptcheck.config import ProviderConfig
from promptcheck.errors import ProviderError
from promptcheck.providers import CompletionRequest, OpenAICompatProvider, build_provider
from tests.helpers import FakeServer, chat_response

REQUEST = CompletionRequest([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=10)


def _provider(server: FakeServer, **kwargs: object) -> OpenAICompatProvider:
    config = ProviderConfig(id="o", model="llama3.2", base_url="http://fake/v1", **kwargs)  # type: ignore[arg-type]
    provider = build_provider(config, transport=server.transport)
    assert isinstance(provider, OpenAICompatProvider)
    return provider


async def test_successful_completion_sends_openai_payload() -> None:
    server = FakeServer(reply=lambda body: chat_response("hello"))
    provider = _provider(server, headers={"X-Test": "1"})
    response = await provider.complete(REQUEST)
    await provider.aclose()
    assert response.text == "hello"
    assert response.latency_ms >= 0
    assert response.raw == {"usage": {"total_tokens": 3}}
    (request,) = server.requests
    assert str(request.url) == "http://fake/v1/chat/completions"
    assert request.headers["X-Test"] == "1"
    assert "Authorization" not in request.headers
    assert server.bodies[0] == {
        "model": "llama3.2",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 10,
    }


async def test_optional_params_omitted() -> None:
    server = FakeServer(reply=lambda body: chat_response("ok"))
    provider = _provider(server)
    await provider.complete(CompletionRequest([{"role": "user", "content": "x"}]))
    assert "temperature" not in server.bodies[0]
    assert "max_tokens" not in server.bodies[0]


async def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PC_TEST_KEY", "sk-123")
    server = FakeServer(reply=lambda body: chat_response("ok"))
    provider = _provider(server, api_key_env="PC_TEST_KEY")
    await provider.complete(REQUEST)
    assert server.requests[0].headers["Authorization"] == "Bearer sk-123"


def test_missing_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PC_MISSING_KEY", raising=False)
    with pytest.raises(ProviderError, match="PC_MISSING_KEY is not set"):
        _provider(FakeServer(), api_key_env="PC_MISSING_KEY")


@pytest.mark.parametrize(
    ("response", "retryable", "detail"),
    [
        (httpx.Response(429, json={"error": {"message": "slow down"}}), True, "slow down"),
        (httpx.Response(503, text="overloaded"), True, "overloaded"),
        (httpx.Response(400, json={"error": "bad model"}), False, "bad model"),
        (httpx.Response(404, json={"detail": "nope"}), False, "nope"),
        (httpx.Response(500, text=""), True, "Internal Server Error"),
    ],
)
async def test_http_errors(response: httpx.Response, retryable: bool, detail: str) -> None:
    provider = _provider(FakeServer(script=[response]))
    with pytest.raises(ProviderError) as exc:
        await provider.complete(REQUEST)
    assert exc.value.status_code == response.status_code
    assert exc.value.retryable is retryable
    assert detail in str(exc.value)


async def test_timeout_is_retryable() -> None:
    provider = _provider(FakeServer(script=[httpx.ReadTimeout("slow")]), timeout=1.5)
    with pytest.raises(ProviderError, match=r"timed out after 1\.5s") as exc:
        await provider.complete(REQUEST)
    assert exc.value.retryable


async def test_connection_error_mentions_server() -> None:
    provider = _provider(FakeServer(script=[httpx.ConnectError("refused")]))
    with pytest.raises(ProviderError, match="ollama serve") as exc:
        await provider.complete(REQUEST)
    assert exc.value.retryable


@pytest.mark.parametrize(
    "response",
    [httpx.Response(200, text="not json"), httpx.Response(200, json={"choices": []})],
)
async def test_unexpected_body(response: httpx.Response) -> None:
    provider = _provider(FakeServer(script=[response]))
    with pytest.raises(ProviderError, match="unexpected response body") as exc:
        await provider.complete(REQUEST)
    assert not exc.value.retryable


async def test_null_content_becomes_empty_string() -> None:
    body = {"choices": [{"message": {"content": None}}]}
    provider = _provider(FakeServer(script=[httpx.Response(200, json=body)]))
    assert (await provider.complete(REQUEST)).text == ""


def test_cache_identity_normalises_base_url() -> None:
    provider = _provider(FakeServer())
    assert provider.cache_identity() == {
        "type": "openai_compat",
        "base_url": "http://fake/v1",
        "model": "llama3.2",
    }
