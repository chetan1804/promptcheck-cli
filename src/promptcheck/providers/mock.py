"""A deterministic, offline provider for tests, demos and CI."""

from __future__ import annotations

import asyncio
import re

from promptcheck.providers.base import CompletionRequest, CompletionResponse, Provider


class MockProvider(Provider):
    """Replies using regex rules from the suite instead of calling a model.

    Rules are tried in order against the full prompt text (system + user messages); the first rule
    whose ``match`` is found returns its ``output``. Without a match the provider returns
    ``default_response`` if set, else echoes the last message back.
    """

    cacheable = False

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        if self.config.latency_ms:
            await asyncio.sleep(self.config.latency_ms / 1000)
        text = self._reply(request)
        return CompletionResponse(text=text, latency_ms=float(self.config.latency_ms))

    def _reply(self, request: CompletionRequest) -> str:
        prompt = request.prompt_text
        for rule in self.config.responses:
            flags = re.IGNORECASE if rule.ignore_case else 0
            if re.search(rule.match, prompt, flags):
                return rule.output
        if self.config.default_response is not None:
            return self.config.default_response
        return request.messages[-1].get("content", "") if request.messages else ""
