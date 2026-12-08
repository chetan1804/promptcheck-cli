"""Provider for any OpenAI-compatible ``/chat/completions`` endpoint (Ollama, vLLM, OpenAI, ...)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from promptcheck.config import ProviderConfig
from promptcheck.errors import ProviderError
from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class OpenAICompatProvider(Provider):
    """Calls ``POST {base_url}/chat/completions``.

    The API key is read from the environment variable named by ``api_key_env``. It is optional,
    because local servers such as Ollama do not need one.
    """

    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        super().__init__(config)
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
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"provider {self.id!r}: unexpected response body: {response.text[:200]!r}"
            ) from exc
        return CompletionResponse(
            text=text if isinstance(text, str) else "",
            latency_ms=latency_ms,
            raw={"usage": data.get("usage", {})},
        )

    async def aclose(self) -> None:
        await self._client.aclose()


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
