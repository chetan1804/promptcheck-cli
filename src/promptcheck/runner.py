"""Execute a suite: render prompts, call providers concurrently, evaluate assertions."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx

from promptcheck.assertions import AssertionContext, AssertionResult, evaluate_assertion
from promptcheck.assertions.base import render_spec
from promptcheck.cache import ResponseCache, cache_key
from promptcheck.config import Case, PromptConfig, Suite, Thresholds, load_suite
from promptcheck.errors import PromptcheckError, ProviderError
from promptcheck.images import attach_images
from promptcheck.metrics import ThresholdCheck, evaluate_thresholds, with_min_pass_rate
from promptcheck.providers import CompletionResponse, Provider, build_provider
from promptcheck.replay import ReplayBlock, ReplaySettings, resolve_replay
from promptcheck.results import Attempt, CaseResult, RunResult
from promptcheck.template import render
from promptcheck.types import Message, ToolCall, Usage, content_text

DEFAULT_CONCURRENCY = 4

T = TypeVar("T")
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


def build_messages(prompt: PromptConfig, variables: Mapping[str, object]) -> list[Message]:
    """Render ``prompt`` into OpenAI-style chat messages."""
    search_path = prompt.search_path
    messages: list[Message] = []
    if prompt.system is not None:
        messages.append(
            {"role": "system", "content": render(prompt.system, variables, search_path)}
        )
    if prompt.messages is not None:
        for message in prompt.messages:
            messages.append(
                {"role": message.role, "content": render(message.text, variables, search_path)}
            )
    else:
        messages.append({"role": "user", "content": render(prompt.text, variables, search_path)})
    return messages


def prompt_text(messages: Sequence[Message]) -> str:
    """The text of the last user message (or the last message), as shown in reports."""
    for message in reversed(messages):
        if message.get("role") == "user":
            return content_text(message.get("content"))
    return content_text(messages[-1].get("content")) if messages else ""


def _select(available: Sequence[str], wanted: Sequence[str] | None, what: str) -> list[str]:
    if not wanted:
        return list(available)
    unknown = [w for w in wanted if w not in available]
    if unknown:
        raise PromptcheckError(
            f"unknown {what}(s): {', '.join(unknown)} (available: {', '.join(available)})"
        )
    return list(dict.fromkeys(wanted))


def select_tests(
    suite: Suite,
    tests: Sequence[int] | None = None,
    tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
) -> list[int]:
    """Test indices to run: ``tests`` (default all), keeping cases with any of ``tags`` and
    dropping cases with any of ``exclude_tags``."""
    indices = list(range(len(suite.tests))) if tests is None else list(tests)
    for index in indices:
        if not 0 <= index < len(suite.tests):
            raise PromptcheckError(f"test index {index} is out of range")
    wanted, unwanted = set(tags or ()), set(exclude_tags or ())
    return [
        i
        for i in indices
        if (not wanted or wanted & set(suite.tests[i].tags))
        and not unwanted & set(suite.tests[i].tags)
    ]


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
        self,
        provider: Provider,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> CompletionResponse:
        request = provider.build_request(
            messages, tools=tools, tool_choice=tool_choice, response_format=response_format
        )
        key: str | None = None
        if use_cache and self.cache is not None and provider.cacheable:
            key = cache_key(
                provider.cache_identity(),
                messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                tools=request.tools,
                tool_choice=request.tool_choice,
                response_format=request.response_format,
            )
            hit = self.cache.get(key)
            if hit is not None:
                return _from_cache(hit)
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
                    "tool_calls": [c.model_dump() for c in response.tool_calls],
                    "usage": response.usage.model_dump() if response.usage else None,
                    "cost_usd": response.cost_usd,
                },
            )
        return response

    async def judge(self, provider_id: str | None, messages: list[Message]) -> str:
        """Send a judge request; ``None`` means the suite's judge provider (or the first one)."""
        target = provider_id or self.suite.judge.provider or self.suite.provider_ids[0]
        response = await self.complete(self.provider(target), messages)
        return response.text

    async def aclose(self) -> None:
        for instance in self.providers.values():
            await instance.aclose()


def _from_cache(hit: dict[str, Any]) -> CompletionResponse:
    usage = hit.get("usage")
    cost = hit.get("cost_usd")
    return CompletionResponse(
        text=str(hit["text"]),
        latency_ms=float(hit.get("latency_ms", 0.0)),
        cached=True,
        tool_calls=[ToolCall.model_validate(c) for c in hit.get("tool_calls") or []],
        usage=Usage.model_validate(usage) if isinstance(usage, dict) else None,
        cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
    )


async def _gather_or_cancel(jobs: Sequence[Awaitable[T]]) -> list[T]:
    """Like ``asyncio.gather``, but the first unexpected exception cancels the remaining jobs.

    This matters for replay: a cassette miss must stop the run before other requests escape the
    replay block.
    """
    tasks = [asyncio.ensure_future(job) for job in jobs]
    if not tasks:
        return []
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                task.result()  # re-raises the job's exception
        return [task.result() for task in tasks]
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run_suite_async(
    suite: Suite,
    *,
    prompts: Sequence[str] | None = None,
    providers: Sequence[str] | None = None,
    tests: Sequence[int] | None = None,
    tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    cache: ResponseCache | bool | None = None,
    cache_dir: str | Path | None = None,
    retry: RetryPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: SleepFn = asyncio.sleep,
    on_result: ResultCallback | None = None,
    replay: ReplaySettings | Literal["auto"] | None = "auto",
    min_pass_rate: float | None = None,
    only: Collection[tuple[str, str, int]] | None = None,
) -> RunResult:
    """Run every selected prompt × provider × test and collect the results.

    Args:
        suite: The loaded suite.
        prompts: Prompt names to run (default: all).
        providers: Provider ids to run (default: all).
        tests: Test indices to run (default: all).
        tags: Only run cases that have at least one of these tags.
        exclude_tags: Skip cases that have any of these tags.
        concurrency: Maximum provider requests in flight at once.
        cache: A :class:`ResponseCache`, ``True`` for on, ``False`` for none, or ``None``
            (default): on, unless replay is active.
        cache_dir: Where the cache lives (default ``.promptcheck/cache``).
        retry: Backoff policy for transient provider errors.
        transport: Optional httpx transport for HTTP providers (used by tests).
        sleep: Coroutine used to wait between retries (injectable for tests).
        on_result: Called with each :class:`CaseResult` as soon as it completes.
        replay: ``"auto"`` (default) resolves llm-replay settings from the suite and the
            ``LLM_REPLAY_*`` environment; pass :class:`ReplaySettings` or ``None`` to override.
        min_pass_rate: Overrides (or adds) ``thresholds.pass_rate``; turns on threshold gating.
        only: Run just these ``(prompt, provider, test index)`` combinations of the selection.
    """
    if concurrency < 1:
        raise PromptcheckError("concurrency must be at least 1")
    prompt_names = _select(suite.prompt_names, prompts, "prompt")
    provider_ids = _select(suite.provider_ids, providers, "provider")
    test_indices = select_tests(suite, tests, tags, exclude_tags)
    replay_settings = resolve_replay(suite) if replay == "auto" else replay

    response_cache: ResponseCache | None
    if isinstance(cache, ResponseCache):
        response_cache = cache
    elif cache is False or (cache is None and replay_settings is not None):
        response_cache = None
    else:
        response_cache = ResponseCache(cache_dir) if cache_dir else ResponseCache()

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
            if only is None or (p, pid, index) in only
        ]
        if replay_settings is not None:
            async with ReplayBlock(replay_settings):
                results = await _gather_or_cancel(jobs)
        else:
            results = await _gather_or_cancel(jobs)
    finally:
        await executor.aclose()

    thresholds = with_min_pass_rate(suite.thresholds, min_pass_rate)
    return RunResult(
        suite=suite.name,
        started_at=started,
        duration_ms=round((time.perf_counter() - clock) * 1000, 2),
        prompts=prompt_names,
        providers=provider_ids,
        results=results,
        prompt_metadata={name: dict(suite.get_prompt(name).metadata) for name in prompt_names},
        thresholds=None if thresholds is None else evaluate_thresholds(results, thresholds),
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
    variables = suite.case_variables(case)
    repeat = suite.case_repeat(case)
    result = CaseResult(
        prompt=prompt.name,
        provider=provider.id,
        test_index=index,
        description=suite.case_label(case, index),
        vars=suite.case_vars(case),
        tags=list(case.tags),
        expected=case.expected,
        min_pass_rate=suite.case_min_pass_rate(case),
    )
    try:
        messages = attach_images(build_messages(prompt, variables), suite.case_images(case))
        result.rendered_prompt = prompt_text(messages)
    except (PromptcheckError, ValueError, OSError) as exc:
        result.error = str(exc)
    else:
        attempts = await asyncio.gather(
            *(
                _attempt(
                    executor, prompt, provider, case, variables, messages, use_cache=repeat == 1
                )
                for _ in range(repeat)
            )
        )
        _apply_attempts(result, list(attempts), repeated=repeat > 1)
    if on_result is not None:
        on_result(result)
    return result


async def _attempt(
    executor: _Executor,
    prompt: PromptConfig,
    provider: Provider,
    case: Case,
    variables: dict[str, Any],
    messages: list[Message],
    *,
    use_cache: bool,
) -> Attempt:
    suite = executor.suite
    attempt = Attempt()
    try:
        response = await executor.complete(
            provider,
            messages,
            tools=prompt.tools,
            tool_choice=prompt.tool_choice,
            response_format=provider.config.response_format or prompt.response_format,
            use_cache=use_cache,
        )
    except PromptcheckError as exc:
        attempt.error = str(exc)
        return attempt
    attempt.output = response.text
    attempt.latency_ms = round(response.latency_ms, 2)
    attempt.cached = response.cached
    attempt.tool_calls = list(response.tool_calls)
    attempt.usage = response.usage
    attempt.cost_usd = response.cost_usd
    ctx = AssertionContext(
        vars=variables,
        prompt=prompt_text(messages),
        latency_ms=response.latency_ms,
        provider_id=provider.id,
        prompt_name=prompt.name,
        test_description=suite.case_label(case, suite.tests.index(case)),
        judge=executor.judge,
        judge_threshold=suite.judge.threshold,
        response=response,
        expected=case.expected,
        tags=list(case.tags),
    )
    for spec in suite.case_assertions(case):
        try:
            rendered = render_spec(spec, variables)
        except (PromptcheckError, ValueError) as exc:
            attempt.assertions.append(
                AssertionResult(
                    type=spec.type, passed=False, message=f"cannot render assertion options: {exc}"
                )
            )
            continue
        attempt.assertions.append(await evaluate_assertion(rendered, response.text, ctx))
    return attempt


def _apply_attempts(result: CaseResult, attempts: list[Attempt], *, repeated: bool) -> None:
    """Copy the representative attempt onto the case and record repeat statistics."""
    shown = next((a for a in attempts if not a.passed), attempts[0])
    result.output = shown.output
    result.latency_ms = shown.latency_ms
    result.cached = shown.cached
    result.assertions = list(shown.assertions)
    result.tool_calls = list(shown.tool_calls)
    result.usage = shown.usage
    result.cost_usd = shown.cost_usd
    if all(a.error is not None for a in attempts):
        result.error = shown.error
    if repeated:
        result.attempts = attempts
        result.pass_rate = round(sum(1 for a in attempts if a.passed) / len(attempts), 4)
        result.usage = _sum_usage(attempts)
        costs = [a.cost_usd for a in attempts if a.cost_usd is not None]
        result.cost_usd = round(sum(costs), 8) if costs else None


def _sum_usage(attempts: Sequence[Attempt]) -> Usage | None:
    usages = [a.usage for a in attempts if a.usage is not None]
    if not usages:
        return None
    return Usage(
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        total_tokens=sum(u.total_tokens for u in usages),
    )


def run_suite(
    suite: Suite | str | Path,
    *,
    prompts: Sequence[str] | None = None,
    providers: Sequence[str] | None = None,
    tests: Sequence[int] | None = None,
    tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    cache: ResponseCache | bool | None = None,
    cache_dir: str | Path | None = None,
    retry: RetryPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    on_result: ResultCallback | None = None,
    replay: ReplaySettings | Literal["auto"] | None = "auto",
    min_pass_rate: float | None = None,
    only: Collection[tuple[str, str, int]] | None = None,
) -> RunResult:
    """Synchronous wrapper around :func:`run_suite_async`; accepts a Suite or a path to one."""
    loaded = suite if isinstance(suite, Suite) else load_suite(suite)
    return asyncio.run(
        run_suite_async(
            loaded,
            prompts=prompts,
            providers=providers,
            tests=tests,
            tags=tags,
            exclude_tags=exclude_tags,
            concurrency=concurrency,
            cache=cache,
            cache_dir=cache_dir,
            retry=retry,
            transport=transport,
            on_result=on_result,
            replay=replay,
            min_pass_rate=min_pass_rate,
            only=only,
        )
    )


def merge_runs(
    runs: Sequence[tuple[Suite, RunResult]], *, min_pass_rate: float | None = None
) -> RunResult:
    """Combine the runs of several suites into one result.

    Every case is labelled with its suite name, and each suite's thresholds are evaluated on
    its own cases. When some suites have thresholds and others do not, the others are held to
    ``pass_rate: 1.0`` (every case passes), as they would be on their own. A single run is
    returned unchanged.
    """
    if not runs:
        raise PromptcheckError("no suites to merge")
    if len(runs) == 1:
        return runs[0][1]
    gates = [with_min_pass_rate(suite.thresholds, min_pass_rate) for suite, _ in runs]
    gated = any(gate is not None for gate in gates)
    results: list[CaseResult] = []
    checks: list[ThresholdCheck] = []
    prompts: list[str] = []
    providers: list[str] = []
    metadata: dict[str, dict[str, Any]] = {}
    for (suite, run), gate in zip(runs, gates, strict=True):
        for case in run.results:
            case.suite = suite.name
        results.extend(run.results)
        if gated:
            checks.extend(evaluate_thresholds(run.results, gate or Thresholds(pass_rate=1.0)))
        prompts.extend(p for p in run.prompts if p not in prompts)
        providers.extend(p for p in run.providers if p not in providers)
        for name, meta in run.prompt_metadata.items():
            metadata[f"{suite.name}: {name}"] = meta
    return RunResult(
        suite=", ".join(suite.name for suite, _ in runs),
        started_at=runs[0][1].started_at,
        duration_ms=round(sum(run.duration_ms for _, run in runs), 2),
        prompts=prompts,
        providers=providers,
        results=results,
        prompt_metadata=metadata,
        thresholds=checks if gated else None,
    )


def check_rendering(suite: Suite) -> list[str]:
    """Render every prompt with every case's variables, and every templated assertion option,
    without calling a model. Returns one message per problem (empty when all render)."""
    problems: list[str] = []
    for index, case in enumerate(suite.tests):
        label = suite.case_label(case, index)
        variables = suite.case_variables(case)
        for prompt in suite.prompts:
            try:
                build_messages(prompt, variables)
            except (PromptcheckError, ValueError) as exc:
                problems.append(f"prompt {prompt.name!r}, test {label!r}: {exc}")
        for spec in suite.case_assertions(case):
            try:
                render_spec(spec, variables)
            except (PromptcheckError, ValueError) as exc:
                problems.append(f"test {label!r}, assertion {spec.type!r}: {exc}")
    return problems
