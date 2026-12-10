"""Aggregate metrics, threshold gates and baseline comparison for a run.

Metrics are computed per *group* (suite × prompt × provider) and overall. Thresholds from the
suite's ``thresholds:`` block are checked per group: a suite that compares two prompts on two
providers must meet its gates in each of the four combinations.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from promptcheck.assertions import AssertionResult
    from promptcheck.config import Thresholds
    from promptcheck.results import CaseResult

SCORE_SCALE = 5.0
"""``llm_judge`` scores run 1–5, so a fractional ``max_drop`` allows ``max_drop × 5`` points."""


class RateMetrics(BaseModel):
    total: int
    passed: int
    pass_rate: float


class AssertionMetrics(BaseModel):
    """One assertion type: how often it passed and, for scored assertions, its scores."""

    count: int
    passed: int
    pass_rate: float
    mean_score: float | None = None
    min_score: float | None = None


class TokenMetrics(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class GroupMetrics(BaseModel):
    """Metrics for one suite × prompt × provider combination."""

    suite: str = ""
    prompt: str
    provider: str
    total: int
    passed: int
    pass_rate: float
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    per_tag: dict[str, RateMetrics] = Field(default_factory=dict)
    assertions: dict[str, AssertionMetrics] = Field(default_factory=dict)

    @property
    def label(self) -> str:
        name = f"{self.prompt} × {self.provider}"
        return f"{self.suite}: {name}" if self.suite else name


class Metrics(BaseModel):
    """The ``metrics`` block of the JSON report."""

    total: int
    passed: int
    pass_rate: float
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    per_tag: dict[str, RateMetrics] = Field(default_factory=dict)
    assertions: dict[str, AssertionMetrics] = Field(default_factory=dict)
    groups: list[GroupMetrics] = Field(default_factory=list)
    tokens: TokenMetrics = Field(default_factory=TokenMetrics)
    cost_usd: float | None = None
    cached: int = 0


class ThresholdCheck(BaseModel):
    """One threshold evaluated for one group."""

    name: str
    """``pass_rate``, ``per_tag.<tag>``, ``assertions.<type>.<field>`` or ``latency_p95_ms``."""
    group: str
    actual: float | None
    required: float
    passed: bool

    @property
    def message(self) -> str:
        shown = "n/a" if self.actual is None else f"{self.actual:g}"
        op = "≤" if self.name == "latency_p95_ms" else "≥"
        return f"{self.group}: {self.name} {shown} (required {op} {self.required:g})"


class BaselineDelta(BaseModel):
    metric: str
    group: str
    before: float
    after: float
    delta: float
    allowed_drop: float
    regressed: bool


class BaselineComparison(BaseModel):
    """How this run compares to an earlier JSON report (``--baseline``)."""

    baseline: str
    max_drop: float
    deltas: list[BaselineDelta] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(d.regressed for d in self.deltas)

    @property
    def regressions(self) -> list[BaselineDelta]:
        return [d for d in self.deltas if d.regressed]


# --------------------------------------------------------------------------- computing


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in 0–1); ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return round(ordered[rank - 1], 2)


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total else 0.0


def _case_assertions(case: CaseResult) -> list[AssertionResult]:
    if case.attempts:
        return [a for attempt in case.attempts for a in attempt.assertions]
    return list(case.assertions)


def _case_latencies(case: CaseResult) -> list[float]:
    if case.attempts:
        return [a.latency_ms for a in case.attempts if a.latency_ms is not None]
    return [] if case.latency_ms is None else [case.latency_ms]


def _tag_rates(cases: Sequence[CaseResult]) -> dict[str, RateMetrics]:
    tags = sorted({tag for case in cases for tag in case.tags})
    out: dict[str, RateMetrics] = {}
    for tag in tags:
        tagged = [c for c in cases if tag in c.tags]
        passed = sum(1 for c in tagged if c.passed)
        out[tag] = RateMetrics(
            total=len(tagged), passed=passed, pass_rate=_rate(passed, len(tagged))
        )
    return out


def _assertion_metrics(cases: Sequence[CaseResult]) -> dict[str, AssertionMetrics]:
    by_type: dict[str, list[AssertionResult]] = {}
    for case in cases:
        for assertion in _case_assertions(case):
            by_type.setdefault(assertion.type, []).append(assertion)
    out: dict[str, AssertionMetrics] = {}
    for name in sorted(by_type):
        results = by_type[name]
        passed = sum(1 for a in results if a.passed)
        scores = [a.score for a in results if a.score is not None]
        out[name] = AssertionMetrics(
            count=len(results),
            passed=passed,
            pass_rate=_rate(passed, len(results)),
            mean_score=round(sum(scores) / len(scores), 4) if scores else None,
            min_score=min(scores) if scores else None,
        )
    return out


def _latencies(cases: Iterable[CaseResult]) -> list[float]:
    return [value for case in cases for value in _case_latencies(case)]


def compute_metrics(cases: Sequence[CaseResult]) -> Metrics:
    """Overall and per-group metrics for ``cases``."""
    groups: dict[tuple[str, str, str], list[CaseResult]] = {}
    for case in cases:
        groups.setdefault((case.suite, case.prompt, case.provider), []).append(case)
    group_metrics = []
    for (suite, prompt, provider), members in groups.items():
        passed = sum(1 for c in members if c.passed)
        latencies = _latencies(members)
        group_metrics.append(
            GroupMetrics(
                suite=suite,
                prompt=prompt,
                provider=provider,
                total=len(members),
                passed=passed,
                pass_rate=_rate(passed, len(members)),
                latency_p50_ms=percentile(latencies, 0.5),
                latency_p95_ms=percentile(latencies, 0.95),
                per_tag=_tag_rates(members),
                assertions=_assertion_metrics(members),
            )
        )
    tokens = TokenMetrics()
    costs: list[float] = []
    for case in cases:
        if case.usage is not None:
            tokens.prompt_tokens += case.usage.prompt_tokens
            tokens.completion_tokens += case.usage.completion_tokens
            tokens.total_tokens += case.usage.total_tokens
        if case.cost_usd is not None:
            costs.append(case.cost_usd)
    passed = sum(1 for c in cases if c.passed)
    latencies = _latencies(cases)
    return Metrics(
        total=len(cases),
        passed=passed,
        pass_rate=_rate(passed, len(cases)),
        latency_p50_ms=percentile(latencies, 0.5),
        latency_p95_ms=percentile(latencies, 0.95),
        per_tag=_tag_rates(cases),
        assertions=_assertion_metrics(cases),
        groups=group_metrics,
        tokens=tokens,
        cost_usd=round(sum(costs), 8) if costs else None,
        cached=sum(1 for c in cases if c.cached),
    )


# --------------------------------------------------------------------------- thresholds


def with_min_pass_rate(
    thresholds: Thresholds | None, min_pass_rate: float | None
) -> Thresholds | None:
    """``thresholds`` with ``pass_rate`` replaced by ``min_pass_rate`` (when given)."""
    if min_pass_rate is None:
        return thresholds
    from promptcheck.config import Thresholds

    base = thresholds or Thresholds()
    return base.model_copy(update={"pass_rate": min_pass_rate})


def evaluate_thresholds(
    cases: Sequence[CaseResult], thresholds: Thresholds
) -> list[ThresholdCheck]:
    """Check ``thresholds`` in every group of ``cases``.

    Tags and assertion types that a group does not have are skipped for that group.
    """
    checks: list[ThresholdCheck] = []

    def check(
        group: GroupMetrics,
        name: str,
        actual: float | None,
        required: float,
        *,
        at_most: bool = False,
    ) -> None:
        if actual is None:
            passed = False
        else:
            passed = actual <= required if at_most else actual + 1e-9 >= required
        checks.append(
            ThresholdCheck(
                name=name, group=group.label, actual=actual, required=required, passed=passed
            )
        )

    for group in compute_metrics(cases).groups:
        if thresholds.pass_rate is not None:
            check(group, "pass_rate", group.pass_rate, thresholds.pass_rate)
        for tag, required in thresholds.per_tag.items():
            if tag in group.per_tag:
                check(group, f"per_tag.{tag}", group.per_tag[tag].pass_rate, required)
        for name, gate in thresholds.assertions.items():
            stats = group.assertions.get(name)
            if stats is None:
                continue
            if gate.pass_rate is not None:
                check(group, f"assertions.{name}.pass_rate", stats.pass_rate, gate.pass_rate)
            if gate.mean_score is not None:
                check(group, f"assertions.{name}.mean_score", stats.mean_score, gate.mean_score)
            if gate.min_score is not None:
                check(group, f"assertions.{name}.min_score", stats.min_score, gate.min_score)
        if thresholds.latency_p95_ms is not None:
            check(
                group,
                "latency_p95_ms",
                group.latency_p95_ms,
                thresholds.latency_p95_ms,
                at_most=True,
            )
    return checks


# --------------------------------------------------------------------------- baseline


def compare_metrics(
    current: Metrics, baseline: Metrics, *, max_drop: float, source: str
) -> BaselineComparison:
    """Compare pass rates (overall, per group, per tag, per assertion) and judge scores.

    A metric regresses when it drops by more than ``max_drop`` (a fraction; ``max_drop × 5``
    points for 1–5 scores). Metrics missing on either side are skipped.
    """
    comparison = BaselineComparison(baseline=source, max_drop=max_drop)

    def add(
        metric: str, group: str, before: float | None, after: float | None, scale: float = 1.0
    ) -> None:
        if before is None or after is None:
            return
        allowed = round(max_drop * scale, 6)
        delta = round(after - before, 4)
        comparison.deltas.append(
            BaselineDelta(
                metric=metric,
                group=group,
                before=before,
                after=after,
                delta=delta,
                allowed_drop=allowed,
                regressed=-delta > allowed + 1e-9,
            )
        )

    add("pass_rate", "overall", baseline.pass_rate, current.pass_rate)
    old_groups = {g.label: g for g in baseline.groups}
    for group in current.groups:
        old = old_groups.get(group.label)
        if old is not None:
            add("pass_rate", group.label, old.pass_rate, group.pass_rate)
    for tag, rates in current.per_tag.items():
        old_tag = baseline.per_tag.get(tag)
        if old_tag is not None:
            add(f"per_tag.{tag}", "overall", old_tag.pass_rate, rates.pass_rate)
    for name, stats in current.assertions.items():
        old_stats = baseline.assertions.get(name)
        if old_stats is None:
            continue
        add(f"assertions.{name}.pass_rate", "overall", old_stats.pass_rate, stats.pass_rate)
        add(
            f"assertions.{name}.mean_score",
            "overall",
            old_stats.mean_score,
            stats.mean_score,
            SCORE_SCALE,
        )
    return comparison
