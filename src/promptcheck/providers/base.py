"""Provider interface shared by every model backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

import httpx

from promptcheck.types import CompletionRequest, CompletionResponse, Message

if TYPE_CHECKING:
    from promptcheck.config import ProviderConfig

__all__ = ["CompletionRequest", "CompletionResponse", "Provider"]


class Provider(ABC):
    """Base class for model backends.

    Subclass it, implement :meth:`complete`, and register the class with
    :func:`promptcheck.providers.register_provider` so suites can use it as a ``type``::

        @register_provider("my_gateway")
        class GatewayProvider(Provider):
            requires_model = True

            async def complete(self, request: CompletionRequest) -> CompletionResponse:
                ...

    Class attributes:
        cacheable: set ``False`` for providers whose responses must never be cached.
        requires_model: set ``True`` to make ``model`` mandatory in the suite.
    """

    cacheable: ClassVar[bool] = True
    requires_model: ClassVar[bool] = False

    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.config = config
        self.transport = transport

    @classmethod
    def validate_config(cls, config: ProviderConfig) -> None:
        """Check type-specific configuration while the suite loads; raise ``ValueError``."""
        if cls.requires_model and not config.model:
            raise ValueError(f"'model' is required for {config.type} providers")

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def options(self) -> dict[str, Any]:
        """The provider's free-form ``options`` block from the suite."""
        return dict(self.config.options)

    def build_request(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ) -> CompletionRequest:
        """Attach this provider's sampling settings to ``messages``."""
        return CompletionRequest(
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
        )

    def cache_identity(self) -> dict[str, Any]:
        """Fields that, with the request, identify a cacheable response."""
        identity: dict[str, Any] = {
            "type": self.config.type,
            "base_url": self.config.base_url.rstrip("/"),
            "model": self.config.model,
        }
        if self.config.options:
            identity["options"] = self.config.options
        return identity

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Send ``request`` to the model and return its reply.

        Raises:
            ProviderError: on failure; set ``retryable=True`` for transient errors.
        """

    async def aclose(self) -> None:  # noqa: B027  (optional hook, default no-op)
        """Release network resources. The default implementation has nothing to release."""
