"""Model providers, the provider registry, and the factory that builds providers from config.

Importing this package registers the built-in types: ``openai_compat``, ``mock`` and ``litellm``
(LiteLLM itself is only imported when a ``litellm`` provider is built).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from promptcheck.providers import litellm_provider as _litellm_provider  # noqa: F401
from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider
from promptcheck.providers.mock import MockProvider
from promptcheck.providers.openai_compat import OpenAICompatProvider
from promptcheck.providers.registry import (
    available_providers,
    get_provider_type,
    register_provider,
    unregister_provider,
)

if TYPE_CHECKING:
    from promptcheck.config import ProviderConfig


def build_provider(
    config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
) -> Provider:
    """Create the provider implementation registered for ``config.type``.

    ``transport`` is handed to every provider; HTTP providers use it (tests inject a mock
    transport).
    """
    try:
        cls = get_provider_type(config.type)
    except KeyError:
        raise ValueError(f"unsupported provider type {config.type!r}") from None
    return cls(config, transport=transport)


__all__ = [
    "CompletionRequest",
    "CompletionResponse",
    "MockProvider",
    "OpenAICompatProvider",
    "Provider",
    "available_providers",
    "build_provider",
    "get_provider_type",
    "register_provider",
    "unregister_provider",
]
