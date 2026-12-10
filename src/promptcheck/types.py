"""Core request/response types shared by providers, the runner and assertions.

This module has no promptcheck dependencies, so any module can import it without cycles.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from pydantic import BaseModel, Field

Message: TypeAlias = dict[str, Any]
"""An OpenAI-style chat message: ``role`` plus ``content`` (a string or a list of content parts),
and optionally ``tool_calls`` / ``tool_call_id`` / ``name``."""


def content_text(content: Any) -> str:
    """The text of a message ``content``: the string itself, or its ``text`` parts joined."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(texts)
    return str(content)


class Usage(BaseModel):
    """Token counts reported by a provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_mapping(cls, data: Any) -> Usage | None:
        """Build from an OpenAI-style ``usage`` object (mapping or attribute object), if present."""
        if data is None:
            return None

        def read(name: str) -> int:
            value = data.get(name) if isinstance(data, Mapping) else getattr(data, name, None)
            return int(value) if isinstance(value, (int, float)) else 0

        prompt, completion = read("prompt_tokens"), read("completion_tokens")
        total = read("total_tokens") or prompt + completion
        if not (prompt or completion or total):
            return None
        return cls(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


class ToolCall(BaseModel):
    """A function call the model asked for. ``arguments`` is parsed from JSON."""

    id: str = ""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""
    """The arguments exactly as the model sent them (useful when they are not valid JSON)."""

    @classmethod
    def parse(cls, *, id: str | None, name: str, arguments: Any) -> ToolCall:
        """Accept arguments as a JSON string, a mapping, or nothing."""
        if isinstance(arguments, Mapping):
            return cls(
                id=id or "",
                name=name,
                arguments=dict(arguments),
                raw_arguments=json.dumps(arguments),
            )
        raw = arguments if isinstance(arguments, str) else ""
        parsed: Any = {}
        if raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {}
        return cls(
            id=id or "",
            name=name,
            arguments=parsed if isinstance(parsed, dict) else {"value": parsed},
            raw_arguments=raw,
        )

    def summary(self) -> str:
        """``name({"arg": ...})`` for reports."""
        return f"{self.name}({json.dumps(self.arguments, ensure_ascii=False)})"


@dataclass(frozen=True)
class CompletionRequest:
    """A chat completion request in OpenAI message format."""

    messages: list[Message]
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None

    @property
    def prompt_text(self) -> str:
        """All message texts joined with blank lines (used by the mock provider)."""
        return "\n\n".join(content_text(m.get("content")) for m in self.messages)


@dataclass
class CompletionResponse:
    """What a provider returned: text, tool calls, usage and timing."""

    text: str
    latency_ms: float
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    cost_usd: float | None = None
