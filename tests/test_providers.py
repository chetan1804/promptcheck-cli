from __future__ import annotations

import time

import pytest

from promptcheck.config import MockRule, ProviderConfig
from promptcheck.providers import CompletionRequest, MockProvider, build_provider


def _mock(**kwargs: object) -> MockProvider:
    provider = build_provider(ProviderConfig(id="m", type="mock", **kwargs))  # type: ignore[arg-type]
    assert isinstance(provider, MockProvider)
    return provider


async def test_mock_first_matching_rule_wins() -> None:
    provider = _mock(
        responses=[MockRule(match="refund", output="billing"), MockRule(match="ref", output="x")]
    )
    request = provider.build_request([{"role": "user", "content": "I want a REFUND"}])
    response = await provider.complete(request)
    assert response.text == "billing"
    assert response.latency_ms == 0


async def test_mock_case_sensitive_rule_and_default() -> None:
    provider = _mock(
        responses=[MockRule(match="refund", output="billing", ignore_case=False)],
        default_response="other",
    )
    response = await provider.complete(CompletionRequest([{"role": "user", "content": "REFUND"}]))
    assert response.text == "other"


async def test_mock_matches_system_message() -> None:
    provider = _mock(responses=[MockRule(match="pirate", output="arr")])
    request = CompletionRequest(
        [{"role": "system", "content": "You are a pirate"}, {"role": "user", "content": "hi"}]
    )
    assert (await provider.complete(request)).text == "arr"


async def test_mock_echo_and_empty() -> None:
    provider = _mock()
    echoed = await provider.complete(CompletionRequest([{"role": "user", "content": "ping"}]))
    assert echoed.text == "ping"
    assert (await provider.complete(CompletionRequest([]))).text == ""


async def test_mock_latency() -> None:
    provider = _mock(latency_ms=20)
    start = time.perf_counter()
    response = await provider.complete(CompletionRequest([{"role": "user", "content": "x"}]))
    assert time.perf_counter() - start >= 0.015
    assert response.latency_ms == 20
    await provider.aclose()


def test_mock_not_cacheable_and_identity() -> None:
    provider = _mock()
    assert provider.cacheable is False
    assert provider.id == "m"
    assert provider.cache_identity()["type"] == "mock"


def test_build_request_uses_config() -> None:
    provider = _mock(temperature=0.7, max_tokens=50)
    request = provider.build_request([{"role": "user", "content": "x"}])
    assert request.temperature == 0.7
    assert request.max_tokens == 50
    assert request.prompt_text == "x"


def test_build_provider_unknown_type() -> None:
    config = ProviderConfig.model_construct(id="z", type="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported provider type"):
        build_provider(config)
