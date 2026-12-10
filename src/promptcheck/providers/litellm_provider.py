"""Provider backed by LiteLLM: one ``model`` string for 100+ APIs.

Install with ``pip install "promptcheck-cli[litellm]"``. Examples of ``model``::

    ollama/qwen2.5:7b-instruct   anthropic/claude-sonnet-4-5   bedrock/anthropic.claude-3-haiku
    gemini/gemini-2.0-flash      groq/llama-3.1-8b-instant      openai/gpt-4o-mini

Keys in the provider's ``options`` block are passed straight to ``litellm.acompletion`` (for
example ``api_base``, ``aws_region_name`` or ``num_retries``).
"""

from __future__ import annotations

import asyncio
import importlib
import os
import time
from types import ModuleType
from typing import TYPE_CHECKING, Any

import httpx

from promptcheck.errors import ProviderError
from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider
from promptcheck.providers.openai_compat import RETRYABLE_STATUS, _get, parse_tool_calls
from promptcheck.providers.registry import register_provider
from promptcheck.types import Usage

if TYPE_CHECKING:
    from promptcheck.config import ProviderConfig

INSTALL_HINT = 'the litellm provider needs LiteLLM: pip install "promptcheck-cli[litellm]"'

#: LiteLLM exception class names that are worth retrying, whatever their status code.
RETRYABLE_ERRORS = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "BadGatewayError",
        "InternalServerError",
        "RateLimitError",
        "ServiceUnavailableError",
        "Timeout",
        "TimeoutError",
    }
)
#: LiteLLM exception class names that retrying cannot fix.
FATAL_ERRORS = frozenset(
    {
        "AuthenticationError",
        "BadRequestError",
        "ContentPolicyViolationError",
        "ContextWindowExceededError",
        "NotFoundError",
        "PermissionDeniedError",
        "UnprocessableEntityError",
        "UnsupportedParamsError",
    }
)


def import_litellm() -> ModuleType:
    """Import LiteLLM lazily, with an install hint when it is missing."""
    try:
        return importlib.import_module("litellm")
    except ImportError as exc:
        raise ProviderError(INSTALL_HINT) from exc


@register_provider("litellm")
class LiteLLMProvider(Provider):
    """Calls ``litellm.acompletion``. ``base_url`` (when set) becomes ``api_base``."""

    requires_model = True

    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        super().__init__(config, transport=transport)
        self._litellm = import_litellm()
        self._api_key: str | None = None
        if config.api_key_env:
            self._api_key = os.environ.get(config.api_key_env)
            if not self._api_key:
                raise ProviderError(
                    f"provider {config.id!r}: environment variable {config.api_key_env} is not set"
                )

    def cache_identity(self) -> dict[str, Any]:
        identity = super().cache_identity()
        if "base_url" not in self.config.model_fields_set:
            identity["base_url"] = None
        return identity

    def completion_kwargs(self, request: CompletionRequest) -> dict[str, Any]:
        """Keyword arguments for ``litellm.acompletion``."""
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": request.messages,
            "timeout": self.config.timeout,
        }
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.tools:
            kwargs["tools"] = request.tools
        if request.tool_choice is not None:
            kwargs["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            kwargs["response_format"] = request.response_format
        if "base_url" in self.config.model_fields_set:
            kwargs["api_base"] = self.config.base_url
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self.config.headers:
            kwargs["extra_headers"] = dict(self.config.headers)
        kwargs.update(self.config.options)
        return kwargs

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()
        try:
            response = await self._litellm.acompletion(**self.completion_kwargs(request))
        except Exception as exc:
            raise map_error(exc, self.id) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        return parse_response(response, latency_ms, self.id)


def map_error(exc: BaseException, provider_id: str) -> ProviderError:
    """Turn a LiteLLM exception into a :class:`ProviderError` with the right ``retryable`` flag.

    A wrapped llm-replay cassette miss is never retryable: replaying again cannot find it.
    """
    names = {cls.__name__ for cls in type(exc).__mro__}
    status = getattr(exc, "status_code", None)
    status_code = status if isinstance(status, int) else None
    if names & FATAL_ERRORS or _caused_by(exc, "CassetteMissError"):
        retryable = False
    elif names & RETRYABLE_ERRORS or isinstance(exc, (asyncio.TimeoutError, httpx.TransportError)):
        retryable = True
    else:
        retryable = status_code in RETRYABLE_STATUS
    detail = str(exc) or type(exc).__name__
    return ProviderError(
        f"provider {provider_id!r}: {type(exc).__name__}: {detail}",
        status_code=status_code,
        retryable=retryable,
    )


def _caused_by(exc: BaseException, class_name: str) -> bool:
    """True if ``exc`` or anything in its cause/context chain is a ``class_name``."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if any(cls.__name__ == class_name for cls in type(current).__mro__):
            return True
        current = current.__cause__ or current.__context__
    return False


def parse_response(response: Any, latency_ms: float, provider_id: str) -> CompletionResponse:
    """Read text, tool calls, usage and cost from a LiteLLM ``ModelResponse`` (or a dict)."""
    try:
        message = _get(_get(response, "choices")[0], "message")
    except (TypeError, IndexError, KeyError) as exc:
        raise ProviderError(f"provider {provider_id!r}: unexpected LiteLLM response") from exc
    text = _get(message, "content")
    hidden = _get(response, "_hidden_params")
    cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
    usage_raw = _get(response, "usage")
    return CompletionResponse(
        text=text if isinstance(text, str) else "",
        latency_ms=latency_ms,
        raw={"model": _get(response, "model")},
        tool_calls=parse_tool_calls(_get(message, "tool_calls")),
        usage=Usage.from_mapping(usage_raw),
        cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
    )
