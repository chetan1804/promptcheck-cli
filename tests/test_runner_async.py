from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from promptcheck.cache import ResponseCache, cache_key
from promptcheck.config import Suite, parse_suite
from promptcheck.errors import PromptcheckError, ProviderError
from promptcheck.providers import CompletionResponse
from promptcheck.runner import RetryPolicy, call_with_retries, run_suite, run_suite_async
from tests.helpers import FakeServer, chat_response, last_user_message

SUITE = """
prompts:
  p: "Echo {{word}}"
providers:
  - id: local
    type: openai_compat
    base_url: http://fake/v1
    model: test-model
tests:
  - vars: {word: alpha}
    assert: [{type: contains, value: alpha}]
  - vars: {word: beta}
    assert: [{type: contains, value: beta}]
  - vars: {word: gamma}
    assert: [{type: contains, value: gamma}]
"""


def _suite() -> Suite:
    return parse_suite(SUITE)


def _echo(body: dict[str, object]) -> httpx.Response:
    return chat_response(last_user_message(body))  # type: ignore[arg-type]


async def _no_sleep(seconds: float) -> None:
    return None


def test_runs_against_openai_compat_provider(tmp_path: Path) -> None:
    server = FakeServer(reply=_echo)
    result = run_suite(_suite(), cache=False, transport=server.transport)
    assert result.ok
    assert [r.output for r in result.results] == ["Echo alpha", "Echo beta", "Echo gamma"]
    assert len(server.requests) == 3


def test_cache_hits_skip_requests(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache")
    server = FakeServer(reply=_echo)
    first = run_suite(_suite(), cache=cache, transport=server.transport)
    assert not any(r.cached for r in first.results)
    assert len(server.requests) == 3

    second = run_suite(_suite(), cache=cache, transport=server.transport)
    assert all(r.cached for r in second.results)
    assert len(server.requests) == 3  # nothing new was sent
    assert [r.output for r in second.results] == [r.output for r in first.results]
    assert cache.hits == 3
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 3


def test_default_cache_dir_is_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    server = FakeServer(reply=_echo)
    run_suite(_suite(), transport=server.transport)
    assert len(list((tmp_path / ".promptcheck" / "cache").rglob("*.json"))) == 3


def test_no_cache_always_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    server = FakeServer(reply=_echo)
    run_suite(_suite(), cache=False, transport=server.transport)
    run_suite(_suite(), cache=False, transport=server.transport)
    assert len(server.requests) == 6
    assert not (tmp_path / ".promptcheck").exists()


async def test_retries_429_then_succeeds() -> None:
    server = FakeServer(
        script=[
            httpx.Response(429, json={"error": {"message": "rate limited"}}),
            httpx.Response(502, text="bad gateway"),
            chat_response("Echo alpha"),
        ]
    )
    delays: list[float] = []

    async def record(seconds: float) -> None:
        delays.append(seconds)

    result = await run_suite_async(
        _suite(),
        tests=[0],
        cache=False,
        transport=server.transport,
        sleep=record,
        retry=RetryPolicy(max_retries=3, base_delay=0.25),
    )
    assert result.ok
    assert len(server.requests) == 3
    assert delays == [0.25, 0.5]


async def test_retries_give_up() -> None:
    server = FakeServer(reply=lambda body: httpx.Response(500, text="down"))
    result = await run_suite_async(
        _suite(),
        tests=[0],
        cache=False,
        transport=server.transport,
        sleep=_no_sleep,
        retry=RetryPolicy(max_retries=2),
    )
    (case,) = result.results
    assert case.status == "error"
    assert "gave up after 3 attempts" in (case.error or "")
    assert len(server.requests) == 3


async def test_non_retryable_error_fails_fast() -> None:
    server = FakeServer(reply=lambda body: httpx.Response(401, json={"error": "bad key"}))
    result = await run_suite_async(
        _suite(), tests=[0], cache=False, transport=server.transport, sleep=_no_sleep
    )
    assert "HTTP 401: bad key" in (result.results[0].error or "")
    assert "gave up" not in (result.results[0].error or "")
    assert len(server.requests) == 1


async def test_errors_are_not_cached(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    server = FakeServer(script=[httpx.Response(400, text="bad"), chat_response("Echo alpha")])
    first = await run_suite_async(_suite(), tests=[0], cache=cache, transport=server.transport)
    assert first.results[0].status == "error"
    second = await run_suite_async(_suite(), tests=[0], cache=cache, transport=server.transport)
    assert second.results[0].passed
    assert not second.results[0].cached


async def test_concurrency_limit_is_respected() -> None:
    in_flight = 0
    peak = 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return chat_response("Echo alpha")

    suite = parse_suite(SUITE.replace("tests:", "tests:\n" + "  - vars: {word: x}\n" * 6, 1))
    await run_suite_async(suite, cache=False, concurrency=2, transport=httpx.MockTransport(slow))
    assert peak == 2


async def test_on_result_callback_and_ordering() -> None:
    seen: list[str] = []
    server = FakeServer(reply=_echo)
    result = await run_suite_async(
        _suite(),
        cache=False,
        transport=server.transport,
        on_result=lambda r: seen.append(r.description),
    )
    assert sorted(seen) == sorted(r.description for r in result.results)
    assert [r.test_index for r in result.results] == [0, 1, 2]


async def test_invalid_arguments() -> None:
    with pytest.raises(PromptcheckError, match="concurrency"):
        await run_suite_async(_suite(), concurrency=0)
    with pytest.raises(PromptcheckError, match="out of range"):
        await run_suite_async(_suite(), tests=[9])


async def test_duplicate_filters_are_deduplicated() -> None:
    server = FakeServer(reply=_echo)
    result = await run_suite_async(
        _suite(), providers=["local", "local"], cache=False, transport=server.transport
    )
    assert result.providers == ["local"]
    assert len(result.results) == 3


async def test_call_with_retries_reraises_original_when_no_retry() -> None:
    async def fail() -> CompletionResponse:
        raise ProviderError("nope", retryable=False)

    with pytest.raises(ProviderError, match=r"^nope$"):
        await call_with_retries(fail, RetryPolicy(), _no_sleep)


def test_retry_policy_delay_caps() -> None:
    policy = RetryPolicy(base_delay=1, max_delay=5)
    assert [policy.delay(i) for i in range(5)] == [1, 2, 4, 5, 5]


def test_cache_key_is_stable_and_sensitive() -> None:
    identity = {"type": "openai_compat", "base_url": "u", "model": "m"}
    messages = [{"role": "user", "content": "hi", "name": "ignored"}]
    a = cache_key(identity, messages, temperature=0, max_tokens=None)
    b = cache_key(dict(reversed(identity.items())), messages, max_tokens=None, temperature=0)
    assert a == b
    assert len(a) == 64
    assert a != cache_key(identity, messages, temperature=0.5)
    assert a != cache_key({**identity, "model": "other"}, messages, temperature=0)


def test_cache_ignores_corrupt_entries_and_clears(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = "ab" + "0" * 62
    assert cache.get(key) is None
    cache.set(key, {"text": "hi", "latency_ms": 5})
    assert cache.get(key) == {"text": "hi", "latency_ms": 5}
    (tmp_path / "ab" / f"{key}.json").write_text("{broken", encoding="utf-8")
    assert cache.get(key) is None
    (tmp_path / "ab" / f"{key}.json").write_text('{"no_text": 1}', encoding="utf-8")
    assert cache.get(key) is None
    assert cache.misses == 3
    assert cache.clear() == 1
    assert ResponseCache(tmp_path / "missing").clear() == 0


def test_cache_set_cleans_temp_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = ResponseCache(tmp_path)

    def boom(src: str, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("promptcheck.cache.os.replace", boom)
    with pytest.raises(OSError, match="disk full"):
        cache.set("cd" + "1" * 62, {"text": "x"})
    assert list(tmp_path.rglob("*.tmp")) == []
