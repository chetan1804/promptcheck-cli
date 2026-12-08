"""Compare two prompts' results test by test."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, computed_field

from promptcheck.errors import PromptcheckError
from promptcheck.results import CaseResult, RunResult


class Change(str, Enum):
    """How a test's outcome moved from the base prompt to the candidate."""

    REGRESSION = "regression"
    FIX = "fix"
    STILL_PASSING = "still_passing"
    STILL_FAILING = "still_failing"


class DiffEntry(BaseModel):
    provider: str
    test_index: int
    description: str
    change: Change
    base_status: str
    candidate_status: str
    base_output: str | None = None
    candidate_output: str | None = None
    candidate_failures: list[str] = []
    base_failures: list[str] = []


class DiffSummary(BaseModel):
    total: int
    regressions: int
    fixes: int
    still_passing: int
    still_failing: int
    base_pass_rate: float
    candidate_pass_rate: float


class DiffResult(BaseModel):
    suite: str
    base: str
    candidate: str
    entries: list[DiffEntry]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> DiffSummary:
        def count(change: Change) -> int:
            return sum(1 for e in self.entries if e.change is change)

        total = len(self.entries)
        base_passed = sum(1 for e in self.entries if e.base_status == "pass")
        cand_passed = sum(1 for e in self.entries if e.candidate_status == "pass")
        return DiffSummary(
            total=total,
            regressions=count(Change.REGRESSION),
            fixes=count(Change.FIX),
            still_passing=count(Change.STILL_PASSING),
            still_failing=count(Change.STILL_FAILING),
            base_pass_rate=round(base_passed / total, 4) if total else 0.0,
            candidate_pass_rate=round(cand_passed / total, 4) if total else 0.0,
        )

    @property
    def regressions(self) -> list[DiffEntry]:
        return [e for e in self.entries if e.change is Change.REGRESSION]

    @property
    def fixes(self) -> list[DiffEntry]:
        return [e for e in self.entries if e.change is Change.FIX]

    @property
    def ok(self) -> bool:
        """True when the candidate introduced no regressions."""
        return not self.regressions


def _failures(result: CaseResult) -> list[str]:
    if result.error is not None:
        return [f"error: {result.error}"]
    return [f"{a.type}: {a.message}" for a in result.failures]


def classify(base_passed: bool, candidate_passed: bool) -> Change:
    if base_passed and not candidate_passed:
        return Change.REGRESSION
    if candidate_passed and not base_passed:
        return Change.FIX
    return Change.STILL_PASSING if base_passed else Change.STILL_FAILING


def compute_diff(run: RunResult, base: str, candidate: str) -> DiffResult:
    """Pair every (provider, test) result of ``base`` with the same case for ``candidate``."""
    for name in (base, candidate):
        if name not in run.prompts:
            raise PromptcheckError(
                f"prompt {name!r} is not in this run (ran: {', '.join(run.prompts)})"
            )
    by_key: dict[tuple[str, str, int], CaseResult] = {
        (r.prompt, r.provider, r.test_index): r for r in run.results
    }
    entries: list[DiffEntry] = []
    for result in run.results:
        if result.prompt != base:
            continue
        other = by_key.get((candidate, result.provider, result.test_index))
        if other is None:
            continue
        entries.append(
            DiffEntry(
                provider=result.provider,
                test_index=result.test_index,
                description=result.description,
                change=classify(result.passed, other.passed),
                base_status=result.status,
                candidate_status=other.status,
                base_output=result.output,
                candidate_output=other.output,
                base_failures=_failures(result),
                candidate_failures=_failures(other),
            )
        )
    return DiffResult(suite=run.suite, base=base, candidate=candidate, entries=entries)
