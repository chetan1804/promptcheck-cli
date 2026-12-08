"""Helpers for faking OpenAI-compatible servers."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

import httpx


def chat_response(text: str, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"total_tokens": 3},
        },
    )


class FakeServer:
    """Records requests and answers with a function of the request (or a scripted sequence)."""

    def __init__(
        self,
        reply: Callable[[dict[str, Any]], httpx.Response] | None = None,
        script: Iterable[httpx.Response | Exception] | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self._reply = reply
        self._script = list(script) if script is not None else None

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._script is not None:
            item = self._script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        assert self._reply is not None
        return self._reply(json.loads(request.content))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def last_user_message(body: dict[str, Any]) -> str:
    return str(body["messages"][-1]["content"])
