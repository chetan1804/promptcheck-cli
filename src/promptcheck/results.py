"""Result models produced by a run. They serialise to the documented JSON report schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, computed_field

from promptcheck.assertions import AssertionResult


class CaseResult(BaseModel):
    """The outcome of one prompt × provider × test combination."""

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

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return self.error is None and all(a.passed for a in self.assertions)

    @property
    def status(self) -> str:
        """``pass``, ``fail`` or ``error``."""
        if self.error is not None:
            return "error"
        return "pass" if self.passed else "fail"

    @property
    def failures(self) -> list[AssertionResult]:
        return [a for a in self.assertions if not a.passed]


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

    @property
    def ok(self) -> bool:
        """True when every case passed."""
        return all(r.passed for r in self.results)
