"""Provider for any OpenAI-compatible ``/chat/completions`` endpoint (Ollama, vLLM, OpenAI, ...)."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

import httpx

from promptcheck.errors import ProviderError
from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider
from promptcheck.providers.registry import register_provider
from promptcheck.types import ToolCall, Usage

if TYPE_CHECKING:
    from promptcheck.config import ProviderConfig

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


@register_provider("openai_compat")
class OpenAICompatProvider(Provider):
    """Calls ``POST {base_url}/chat/completions``.

    The API key is read from the environment variable named by ``api_key_env``. It is optional,
    because local servers such as Ollama do not need one. Keys in ``options`` are added to the
    request body (for example ``top_p`` or ``seed``).
    """

    requires_model = True

    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        super().__init__(config, transport=transport)
        headers = {"Content-Type": "application/json", **config.headers}
        if config.api_key_env:
            key = os.environ.get(config.api_key_env)
            if not key:
                raise ProviderError(
                    f"provider {config.id!r}: environment variable {config.api_key_env} is not set"
                )
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(config.timeout),
            transport=transport,
        )

    def payload(self, request: CompletionRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": request.messages,
            "stream": False,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.tools:
            body["tools"] = request.tools
        if request.tool_choice is not None:
            body["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            body["response_format"] = request.response_format
        body.update(self.config.options)
        return body

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()
        try:
            response = await self._client.post("chat/completions", json=self.payload(request))
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"provider {self.id!r}: request timed out after {self.config.timeout:g}s",
                retryable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                f"provider {self.id!r}: cannot reach {self.config.base_url} ({exc}). "
                "Is the server running? For Ollama: `ollama serve`.",
                retryable=True,
            ) from exc
        latency_ms = (time.perf_counter() - start) * 1000

        if response.status_code >= 400:
            raise ProviderError(
                f"provider {self.id!r}: HTTP {response.status_code}: {_error_detail(response)}",
                status_code=response.status_code,
                retryable=response.status_code in RETRYABLE_STATUS,
            )
        try:
            data = response.json()
            message = data["choices"][0]["message"]
            text = message.get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(
                f"provider {self.id!r}: unexpected response body: {response.text[:200]!r}"
            ) from exc
        return CompletionResponse(
            text=text if isinstance(text, str) else "",
            latency_ms=latency_ms,
            raw={"usage": data.get("usage", {})},
            tool_calls=parse_tool_calls(message.get("tool_calls")),
            usage=Usage.from_mapping(data.get("usage")),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def parse_tool_calls(raw: Any) -> list[ToolCall]:
    """Parse OpenAI-style ``tool_calls`` (dicts or SDK objects) into :class:`ToolCall` objects."""
    calls: list[ToolCall] = []
    if not isinstance(raw, list):
        return calls
    for item in raw:
        function = _get(item, "function")
        name = _get(function, "name")
        if not isinstance(name, str):
            continue
        call_id = _get(item, "id")
        calls.append(
            ToolCall.parse(
                id=call_id if isinstance(call_id, str) else None,
                name=name,
                arguments=_get(function, "arguments"),
            )
        )
    return calls


def _get(obj: Any, name: str) -> Any:
    """Read ``name`` from a mapping or an attribute object."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or response.reason_phrase
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and "message" in error:
            return str(error["message"])
        if isinstance(error, str):
            return error
    return str(body)[:200]
