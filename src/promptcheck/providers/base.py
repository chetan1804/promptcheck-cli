"""Provider interface shared by every model backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from promptcheck.config import ProviderConfig


@dataclass(frozen=True)
class CompletionRequest:
    """A chat completion request in OpenAI message format."""

    messages: list[dict[str, str]]
    temperature: float | None = None
    max_tokens: int | None = None

    @property
    def prompt_text(self) -> str:
        """All message contents joined with blank lines (used by the mock provider)."""
        return "\n\n".join(m.get("content", "") for m in self.messages)


@dataclass
class CompletionResponse:
    """The text a provider produced and how long it took."""

    text: str
    latency_ms: float
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


class Provider(ABC):
    """Base class for model backends.

    Subclasses implement :meth:`complete`. Set ``cacheable = False`` for providers whose responses
    should never be written to the disk cache.
    """

    cacheable: ClassVar[bool] = True

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @property
    def id(self) -> str:
        return self.config.id

    def build_request(self, messages: list[dict[str, str]]) -> CompletionRequest:
        """Attach this provider's sampling settings to ``messages``."""
        return CompletionRequest(
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

    def cache_identity(self) -> dict[str, Any]:
        """Fields that, with the request, identify a cacheable response."""
        return {
            "type": self.config.type,
            "base_url": self.config.base_url.rstrip("/"),
            "model": self.config.model,
        }

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Send ``request`` to the model and return its reply.

        Raises:
            ProviderError: on failure; set ``retryable=True`` for transient errors.
        """

    async def aclose(self) -> None:  # noqa: B027  (optional hook, default no-op)
        """Release network resources. The default implementation has nothing to release."""
