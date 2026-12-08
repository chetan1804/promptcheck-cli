"""Exception types raised by promptcheck."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class PromptcheckError(Exception):
    """Base class for all promptcheck errors."""


@dataclass(frozen=True)
class ConfigIssue:
    """A single problem found while loading a suite file."""

    location: str
    message: str
    line: int | None = None

    def format(self) -> str:
        where = self.location or "<root>"
        if self.line is not None:
            where = f"{where} (line {self.line})"
        return f"{where}: {self.message}"


class ConfigError(PromptcheckError):
    """Raised when a suite file cannot be parsed or fails validation."""

    def __init__(self, source: Path | str | None, issues: list[ConfigIssue]) -> None:
        self.source = str(source) if source is not None else None
        self.issues = issues
        super().__init__(self._render())

    def _render(self) -> str:
        header = f"Invalid suite {self.source}" if self.source else "Invalid suite"
        plural = "s" if len(self.issues) != 1 else ""
        lines = [f"{header} ({len(self.issues)} problem{plural}):"]
        lines.extend(f"  - {issue.format()}" for issue in self.issues)
        return "\n".join(lines)


class TemplateRenderError(PromptcheckError):
    """Raised when a prompt template cannot be rendered with the given variables."""


class ProviderError(PromptcheckError):
    """Raised by providers when a completion request fails.

    ``retryable`` marks failures worth retrying (HTTP 429, 5xx, timeouts, connection errors).
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, retryable: bool = False
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(message)
