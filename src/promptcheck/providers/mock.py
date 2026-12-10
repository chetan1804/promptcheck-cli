"""A deterministic, offline provider for tests, demos and CI."""

from __future__ import annotations

import asyncio
import re

from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider
from promptcheck.providers.registry import register_provider
from promptcheck.types import ToolCall, content_text


@register_provider("mock")
class MockProvider(Provider):
    """Replies using regex rules from the suite instead of calling a model.

    Rules are tried in order against the full prompt text (system + user messages, text parts
    only, so images are ignored); the first rule whose ``match`` is found returns its ``output``,
    plus any canned ``tool_calls`` and ``usage``. Without a match the provider returns
    ``default_response`` if set, else echoes the last message back.
    """

    cacheable = False

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        if self.config.latency_ms:
            await asyncio.sleep(self.config.latency_ms / 1000)
        latency = float(self.config.latency_ms)
        prompt = request.prompt_text
        for rule in self.config.responses:
            flags = re.IGNORECASE if rule.ignore_case else 0
            if re.search(rule.match, prompt, flags):
                calls = [
                    ToolCall.parse(
                        id=call.id or f"call_{i}", name=call.name, arguments=call.arguments
                    )
                    for i, call in enumerate(rule.tool_calls)
                ]
                return CompletionResponse(
                    text=rule.output, latency_ms=latency, tool_calls=calls, usage=rule.usage
                )
        if self.config.default_response is not None:
            return CompletionResponse(text=self.config.default_response, latency_ms=latency)
        last = request.messages[-1] if request.messages else {}
        return CompletionResponse(text=content_text(last.get("content")), latency_ms=latency)
