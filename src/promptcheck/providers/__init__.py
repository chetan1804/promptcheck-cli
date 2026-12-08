"""Model providers and the factory that builds them from config."""

from __future__ import annotations

import httpx

from promptcheck.config import ProviderConfig
from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider
from promptcheck.providers.mock import MockProvider
from promptcheck.providers.openai_compat import OpenAICompatProvider


def build_provider(
    config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
) -> Provider:
    """Create the provider implementation for ``config.type``.

    ``transport`` is handed to HTTP-based providers; tests use it to inject a mock transport.
    """
    if config.type == "mock":
        return MockProvider(config)
    if config.type == "openai_compat":
        return OpenAICompatProvider(config, transport=transport)
    raise ValueError(f"unsupported provider type {config.type!r}")


__all__ = [
    "CompletionRequest",
    "CompletionResponse",
    "MockProvider",
    "OpenAICompatProvider",
    "Provider",
    "build_provider",
]
