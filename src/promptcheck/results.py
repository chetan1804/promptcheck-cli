"""Result models produced by a run. They serialise to the documented JSON report schema."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    computed_field,
    model_serializer,
)

from promptcheck.assertions import AssertionResult
from promptcheck.errors import PromptcheckError
from promptcheck.metrics import BaselineComparison, Metrics, ThresholdCheck, compute_metrics
from promptcheck.types import ToolCall, Usage

#: Optional result fields, left out of serialised output while they hold these default values,
#: so v0.1.0 suites produce the same JSON keys as before.
_OPTIONAL_CASE_FIELDS: dict[str, Any] = {
    "suite": "",
    "tags": [],
    "expected": None,
    "tool_calls": [],
    "usage": None,
    "cost_usd": None,
    "attempts": [],
    "pass_rate": None,
    "min_pass_rate": 1.0,
}


def _drop_defaults(data: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    for key, default in defaults.items():
        if key in data and data[key] == default:
            del data[key]
    return data


class Attempt(BaseModel):
    """One of several runs of a case when ``repeat`` > 1."""

    output: str | None = None
    latency_ms: float | None = None
    cached: bool = False
    error: str | None = None
    assertions: list[AssertionResult] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage | None = None
    cost_usd: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return self.error is None and all(a.passed for a in self.assertions)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        return _drop_defaults(data, {"tool_calls": [], "usage": None, "cost_usd": None})


class CaseResult(BaseModel):
    """The outcome of one prompt × provider × test combination.

    With ``repeat`` > 1 every run is in ``attempts``; the top-level output and assertions show the
    first failing attempt (or the first one), and the case passes when
    ``pass_rate >= min_pass_rate``.
    """

    prompt: str
    provider: str
    test_index: int
    description: str
    vars: dict[str, Any] = Field(default_factory=dict)
    rendered_prompt: str = ""
    output: str | None = None
    latency_ms: float | None = None
    cached: bool = False
    error: str | None = None
    assertions: list[AssertionResult] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage | None = None
    cost_usd: float | None = None
    suite: str = ""
    tags: list[str] = Field(default_factory=list)
    expected: Any = None
    attempts: list[Attempt] = Field(default_factory=list)
    pass_rate: float | None = None
    min_pass_rate: float = 1.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        if self.error is not None:
            return False
        if self.attempts:
            return (self.pass_rate or 0.0) + 1e-9 >= self.min_pass_rate
        return all(a.passed for a in self.assertions)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        return _drop_defaults(data, _OPTIONAL_CASE_FIELDS)

    @property
    def status(self) -> str:
        """``pass``, ``fail`` or ``error``."""
        if self.error is not None:
            return "error"
        return "pass" if self.passed else "fail"

    @property
    def failures(self) -> list[AssertionResult]:
        return [a for a in self.assertions if not a.passed]

    @property
    def display_output(self) -> str:
        """The output text, or the tool calls when the model answered only with tool calls."""
        if self.output or not self.tool_calls:
            return self.output or ""
        return "\n".join(f"→ {call.summary()}" for call in self.tool_calls)

    @property
    def key(self) -> str:
        """A stable identity across runs: suite, prompt, provider and test."""
        return f"{self.suite}::{self.prompt}::{self.provider}::{self.description}"


class Summary(BaseModel):
    total: int
    passed: int
    failed: int
    errors: int
    pass_rate: float


class RunResult(BaseModel):
    """Everything a run produced."""

    suite: str
    started_at: datetime
    duration_ms: float
    prompts: list[str]
    providers: list[str]
    results: list[CaseResult]
    prompt_metadata: dict[str, dict[str, Any]] = Field(default_factory=dict)
    thresholds: list[ThresholdCheck] | None = None
    """Threshold checks, when the suite (or ``--min-pass-rate``) set any; they decide :attr:`ok`."""
    baseline: BaselineComparison | None = None
    """Comparison with an earlier report (``--baseline``)."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> Summary:
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        errors = sum(1 for r in self.results if r.error is not None)
        return Summary(
            total=total,
            passed=passed,
            failed=total - passed - errors,
            errors=errors,
            pass_rate=round(passed / total, 4) if total else 0.0,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def metrics(self) -> Metrics:
        return compute_metrics(self.results)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        return _drop_defaults(data, {"thresholds": None, "baseline": None})

    @property
    def gated(self) -> bool:
        """True when thresholds, not individual failures, decide the outcome."""
        return self.thresholds is not None

    @property
    def ok(self) -> bool:
        """The run's verdict: every threshold met (or, without thresholds, every case passed),
        and no regression against the baseline."""
        if self.baseline is not None and not self.baseline.ok:
            return False
        if self.thresholds is not None:
            return all(check.passed for check in self.thresholds)
        return all(r.passed for r in self.results)

    @property
    def failed_thresholds(self) -> list[ThresholdCheck]:
        return [c for c in self.thresholds or [] if not c.passed]


def load_report(path: str | Path) -> RunResult:
    """Read a JSON report written by ``promptcheck run -f json`` (any version).

    Raises:
        PromptcheckError: if the file is missing or is not a promptcheck run report.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise PromptcheckError(f"cannot read baseline {path}: {exc.strerror}") from None
    except ValueError as exc:
        raise PromptcheckError(f"baseline {path} is not valid JSON: {exc}") from None
    if not isinstance(data, dict) or data.get("kind", "promptcheck.run") != "promptcheck.run":
        raise PromptcheckError(f"baseline {path} is not a promptcheck run report")
    try:
        return RunResult.model_validate(data)
    except ValueError as exc:
        raise PromptcheckError(f"baseline {path} is not a promptcheck run report: {exc}") from None
