"""Execute a suite: render prompts, call providers concurrently, evaluate assertions."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from promptcheck.assertions import AssertionContext, evaluate_assertion
from promptcheck.cache import ResponseCache, cache_key
from promptcheck.config import Case, PromptConfig, Suite, load_suite
from promptcheck.errors import PromptcheckError, ProviderError
from promptcheck.providers import CompletionResponse, Provider, build_provider
from promptcheck.results import CaseResult, RunResult
from promptcheck.template import render

DEFAULT_CONCURRENCY = 4

SleepFn = Callable[[float], Awaitable[None]]
ResultCallback = Callable[[CaseResult], None]


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff for retryable provider errors (HTTP 429/5xx, timeouts, network)."""

    max_retries: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0

    def delay(self, attempt: int) -> float:
        """Seconds to wait before retry number ``attempt`` (0-based): base · 2^attempt, capped."""
        return float(min(self.max_delay, self.base_delay * (2**attempt)))


async def call_with_retries(
    call: Callable[[], Awaitable[CompletionResponse]],
    policy: RetryPolicy,
    sleep: SleepFn = asyncio.sleep,
) -> CompletionResponse:
    """Await ``call()``, retrying retryable :class:`ProviderError` failures per ``policy``."""
    attempt = 0
    while True:
        try:
            return await call()
        except ProviderError as exc:
            if not exc.retryable or attempt >= policy.max_retries:
                if attempt:
                    raise ProviderError(
                        f"{exc} (gave up after {attempt + 1} attempts)",
                        status_code=exc.status_code,
                        retryable=exc.retryable,
                    ) from exc
                raise
            await sleep(policy.delay(attempt))
            attempt += 1


def build_messages(prompt: PromptConfig, variables: Mapping[str, object]) -> list[dict[str, str]]:
    """Render ``prompt`` into OpenAI-style chat messages."""
    messages: list[dict[str, str]] = []
    if prompt.system is not None:
        messages.append({"role": "system", "content": render(prompt.system, variables)})
    messages.append({"role": "user", "content": render(prompt.text, variables)})
    return messages


def _select(available: Sequence[str], wanted: Sequence[str] | None, what: str) -> list[str]:
    if not wanted:
        return list(available)
    unknown = [w for w in wanted if w not in available]
    if unknown:
        raise PromptcheckError(
            f"unknown {what}(s): {', '.join(unknown)} (available: {', '.join(available)})"
        )
    return list(dict.fromkeys(wanted))


@dataclass
class _Executor:
    """Shared state for one run: provider instances, cache, retries and the concurrency limit."""

    suite: Suite
    semaphore: asyncio.Semaphore
    cache: ResponseCache | None
    retry: RetryPolicy
    sleep: SleepFn
    transport: httpx.AsyncBaseTransport | None
    providers: dict[str, Provider] = field(default_factory=dict)

    def provider(self, provider_id: str) -> Provider:
        if provider_id not in self.providers:
            config = self.suite.get_provider(provider_id)
            self.providers[provider_id] = build_provider(config, transport=self.transport)
        return self.providers[provider_id]

    async def complete(
        self, provider: Provider, messages: list[dict[str, str]]
    ) -> CompletionResponse:
        request = provider.build_request(messages)
        key: str | None = None
        if self.cache is not None and provider.cacheable:
            key = cache_key(
                provider.cache_identity(),
                messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            hit = self.cache.get(key)
            if hit is not None:
                return CompletionResponse(
                    text=str(hit["text"]),
                    latency_ms=float(hit.get("latency_ms", 0.0)),
                    cached=True,
                )
        async with self.semaphore:
            response = await call_with_retries(
                lambda: provider.complete(request), self.retry, self.sleep
            )
        if key is not None and self.cache is not None:
            self.cache.set(
                key,
                {
                    "text": response.text,
                    "latency_ms": response.latency_ms,
                    "model": provider.config.model,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        return response

    async def judge(self, provider_id: str | None, messages: list[dict[str, str]]) -> str:
        """Send a judge request; ``None`` means the suite's judge provider (or the first one)."""
        target = provider_id or self.suite.judge.provider or self.suite.provider_ids[0]
        response = await self.complete(self.provider(target), messages)
        return response.text

    async def aclose(self) -> None:
        for instance in self.providers.values():
            await instance.aclose()


async def run_suite_async(
    suite: Suite,
    *,
    prompts: Sequence[str] | None = None,
    providers: Sequence[str] | None = None,
    tests: Sequence[int] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    cache: ResponseCache | bool = True,
    retry: RetryPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: SleepFn = asyncio.sleep,
    on_result: ResultCallback | None = None,
) -> RunResult:
    """Run every selected prompt × provider × test and collect the results.

    Args:
        suite: The loaded suite.
        prompts: Prompt names to run (default: all).
        providers: Provider ids to run (default: all).
        tests: Test indices to run (default: all).
        concurrency: Maximum provider requests in flight at once.
        cache: A :class:`ResponseCache`, ``True`` for ``.promptcheck/cache`` or ``False`` for none.
        retry: Backoff policy for transient provider errors.
        transport: Optional httpx transport for HTTP providers (used by tests).
        sleep: Coroutine used to wait between retries (injectable for tests).
        on_result: Called with each :class:`CaseResult` as soon as it completes.
    """
    if concurrency < 1:
        raise PromptcheckError("concurrency must be at least 1")
    prompt_names = _select(suite.prompt_names, prompts, "prompt")
    provider_ids = _select(suite.provider_ids, providers, "provider")
    test_indices = list(range(len(suite.tests))) if tests is None else list(tests)
    for index in test_indices:
        if not 0 <= index < len(suite.tests):
            raise PromptcheckError(f"test index {index} is out of range")

    response_cache: ResponseCache | None
    if isinstance(cache, ResponseCache):
        response_cache = cache
    else:
        response_cache = ResponseCache() if cache else None

    executor = _Executor(
        suite=suite,
        semaphore=asyncio.Semaphore(concurrency),
        cache=response_cache,
        retry=retry or RetryPolicy(),
        sleep=sleep,
        transport=transport,
    )
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    try:
        for provider_id in provider_ids:
            executor.provider(provider_id)
        jobs = [
            _run_case(executor, suite.get_prompt(p), executor.provider(pid), index, on_result)
            for p in prompt_names
            for pid in provider_ids
            for index in test_indices
        ]
        results = list(await asyncio.gather(*jobs))
    finally:
        await executor.aclose()

    return RunResult(
        suite=suite.name,
        started_at=started,
        duration_ms=round((time.perf_counter() - clock) * 1000, 2),
        prompts=prompt_names,
        providers=provider_ids,
        results=results,
    )


async def _run_case(
    executor: _Executor,
    prompt: PromptConfig,
    provider: Provider,
    index: int,
    on_result: ResultCallback | None,
) -> CaseResult:
    suite = executor.suite
    case: Case = suite.tests[index]
    variables = suite.case_vars(case)
    result = CaseResult(
        prompt=prompt.name,
        provider=provider.id,
        test_index=index,
        description=suite.case_label(case, index),
        vars=variables,
    )
    try:
        messages = build_messages(prompt, variables)
        result.rendered_prompt = messages[-1]["content"]
        response = await executor.complete(provider, messages)
    except PromptcheckError as exc:
        result.error = str(exc)
    else:
        result.output = response.text
        result.latency_ms = round(response.latency_ms, 2)
        result.cached = response.cached
        ctx = AssertionContext(
            vars=variables,
            prompt=result.rendered_prompt,
            latency_ms=response.latency_ms,
            provider_id=provider.id,
            prompt_name=prompt.name,
            test_description=result.description,
            judge=executor.judge,
            judge_threshold=suite.judge.threshold,
        )
        for spec in suite.case_assertions(case):
            result.assertions.append(await evaluate_assertion(spec, response.text, ctx))
    if on_result is not None:
        on_result(result)
    return result


def run_suite(
    suite: Suite | str | Path,
    *,
    prompts: Sequence[str] | None = None,
    providers: Sequence[str] | None = None,
    tests: Sequence[int] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    cache: ResponseCache | bool = True,
    retry: RetryPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    on_result: ResultCallback | None = None,
) -> RunResult:
    """Synchronous wrapper around :func:`run_suite_async`; accepts a Suite or a path to one."""
    loaded = suite if isinstance(suite, Suite) else load_suite(suite)
    return asyncio.run(
        run_suite_async(
            loaded,
            prompts=prompts,
            providers=providers,
            tests=tests,
            concurrency=concurrency,
            cache=cache,
            retry=retry,
            transport=transport,
            on_result=on_result,
        )
    )
