"""Rich terminal output."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.text import Text

from promptcheck.diff import Change, DiffResult
from promptcheck.metrics import BaselineComparison
from promptcheck.results import CaseResult, RunResult

_STATUS_STYLE = {"pass": "bold green", "fail": "bold red", "error": "bold yellow"}
_STATUS_LABEL = {"pass": "PASS", "fail": "FAIL", "error": "ERROR"}


def _short(suite: str) -> str:
    """``router.promptcheck.yaml`` → ``router``."""
    for suffix in (".yaml", ".yml", ".promptcheck"):
        suite = suite.removesuffix(suffix)
    return suite


def _details(result: CaseResult) -> str:
    if result.error is not None:
        return result.error
    lines = [f"{a.type}: {a.message}" for a in result.failures]
    if lines and not result.output and result.tool_calls:
        lines.append(result.display_output)
    return "\n".join(lines)


def render_table(run: RunResult, console: Console, *, show_passed: bool = True) -> None:
    """Print one row per case and a summary line."""
    table = Table(title=f"promptcheck · {run.suite}", title_style="bold", expand=False)
    table.add_column("Prompt", style="cyan", no_wrap=True)
    table.add_column("Provider", style="magenta", no_wrap=True)
    table.add_column("Test", overflow="fold")
    table.add_column("Status", justify="center", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)
    show_tokens = any(r.usage is not None for r in run.results)
    if show_tokens:
        table.add_column("Tokens", justify="right", no_wrap=True)
    table.add_column("Details", overflow="fold")
    for result in run.results:
        if result.passed and not show_passed:
            continue
        latency = "-" if result.latency_ms is None else f"{result.latency_ms:.0f} ms"
        if result.cached:
            latency += " (cache)"
        status = result.status
        test = Text(f"{_short(result.suite)} › ", style="dim") if result.suite else Text()
        test.append(result.description)
        if result.tags:
            test.append(f" [{', '.join(result.tags)}]", style="dim")
        label = Text(_STATUS_LABEL[status], style=_STATUS_STYLE[status])
        if result.pass_rate is not None:
            label.append(f" {result.pass_rate:.0%}", style="dim")
        cells: list[str | Text] = [result.prompt, result.provider, test, label, latency]
        if show_tokens:
            cells.append("-" if result.usage is None else f"{result.usage.total_tokens:,}")
        cells.append(_details(result))
        table.add_row(*cells)
    console.print(table)
    render_thresholds(run, console, show_passed=show_passed)
    render_summary(run, console)


def render_summary(run: RunResult, console: Console) -> None:
    s = run.summary
    style = "green" if run.ok else "red"
    parts: list[str | tuple[str, str]] = [
        (f"{s.passed} passed", "green"),
        ", ",
        (f"{s.failed} failed", "red" if s.failed else "dim"),
        ", ",
        (f"{s.errors} errors", "yellow" if s.errors else "dim"),
        f" · {s.total} total · ",
        (f"{s.pass_rate:.0%} pass rate", style),
        f" · {run.duration_ms / 1000:.2f}s",
    ]
    metrics = run.metrics
    if metrics.tokens.total_tokens:
        parts.append(f" · {metrics.tokens.total_tokens:,} tokens")
    if metrics.cost_usd is not None:
        parts.append(f" · ${metrics.cost_usd:.4f}")
    console.print(Text.assemble(*parts))
    if run.thresholds is not None:
        failed = run.failed_thresholds
        if failed:
            console.print(
                Text(f"{len(failed)} of {len(run.thresholds)} threshold(s) not met", "bold red")
            )
        else:
            console.print(Text(f"all {len(run.thresholds)} threshold(s) met", "green"))


def render_thresholds(run: RunResult, console: Console, *, show_passed: bool = True) -> None:
    """Print one row per threshold check (nothing when the run has no thresholds)."""
    if not run.thresholds:
        return
    table = Table(title="Thresholds", title_style="bold")
    table.add_column("Group", style="cyan")
    table.add_column("Threshold")
    table.add_column("Actual", justify="right")
    table.add_column("Required", justify="right")
    table.add_column("Status", justify="center")
    for check in run.thresholds:
        if check.passed and not show_passed:
            continue
        op = "≤" if check.name == "latency_p95_ms" else "≥"
        table.add_row(
            check.group,
            check.name,
            "n/a" if check.actual is None else f"{check.actual:g}",
            f"{op} {check.required:g}",
            Text("MET", style="bold green") if check.passed else Text("NOT MET", style="bold red"),
        )
    console.print(table)


def render_baseline(comparison: BaselineComparison, console: Console) -> None:
    """Print the change of every compared metric against the baseline report."""
    table = Table(
        title=f"Baseline · {comparison.baseline} · max drop {comparison.max_drop:g}",
        title_style="bold",
    )
    table.add_column("Metric")
    table.add_column("Group", style="cyan")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    table.add_column("Δ", justify="right")
    table.add_column("Status", justify="center")
    for delta in comparison.deltas:
        if delta.regressed:
            status = Text("REGRESSION", style="bold red")
        elif delta.delta > 0:
            status = Text("better", style="green")
        else:
            status = Text("ok", style="dim")
        table.add_row(
            delta.metric,
            delta.group,
            f"{delta.before:g}",
            f"{delta.after:g}",
            f"{delta.delta:+g}",
            status,
        )
    console.print(table)
    regressions = comparison.regressions
    if regressions:
        console.print(Text(f"{len(regressions)} regression(s) against the baseline", "bold red"))


_CHANGE_STYLE = {
    Change.REGRESSION: ("REGRESSION", "bold red"),
    Change.FIX: ("FIXED", "bold green"),
    Change.STILL_PASSING: ("pass → pass", "dim"),
    Change.STILL_FAILING: ("fail → fail", "yellow"),
}


def render_diff(diff: DiffResult, console: Console, *, show_unchanged: bool = True) -> None:
    """Print per-test changes between two prompts plus summary counts."""
    table = Table(
        title=f"promptcheck diff · {diff.base} → {diff.candidate} · {diff.suite}",
        title_style="bold",
    )
    table.add_column("Provider", style="magenta", no_wrap=True)
    table.add_column("Test")
    table.add_column("Change", no_wrap=True)
    table.add_column(diff.base, justify="center", no_wrap=True)
    table.add_column(diff.candidate, justify="center", no_wrap=True)
    table.add_column("Details", overflow="fold")
    order = [Change.REGRESSION, Change.FIX, Change.STILL_FAILING, Change.STILL_PASSING]
    for entry in sorted(diff.entries, key=lambda e: (order.index(e.change), e.test_index)):
        unchanged = entry.change in (Change.STILL_PASSING, Change.STILL_FAILING)
        if unchanged and not show_unchanged:
            continue
        label, style = _CHANGE_STYLE[entry.change]
        if entry.change is Change.REGRESSION or entry.change is Change.STILL_FAILING:
            details = "\n".join(entry.candidate_failures)
        elif entry.change is Change.FIX:
            details = "\n".join(f"fixed {f}" for f in entry.base_failures)
        else:
            details = ""
        table.add_row(
            entry.provider,
            entry.description,
            Text(label, style=style),
            Text(entry.base_status.upper(), style=_STATUS_STYLE[entry.base_status]),
            Text(entry.candidate_status.upper(), style=_STATUS_STYLE[entry.candidate_status]),
            details,
        )
    console.print(table)
    s = diff.summary
    console.print(
        Text.assemble(
            (f"{s.regressions} regression(s)", "bold red" if s.regressions else "dim"),
            ", ",
            (f"{s.fixes} fix(es)", "bold green" if s.fixes else "dim"),
            f", {s.still_passing} still passing, {s.still_failing} still failing · ",
            f"pass rate {s.base_pass_rate:.0%} → ",
            (
                f"{s.candidate_pass_rate:.0%}",
                "green" if s.candidate_pass_rate >= s.base_pass_rate else "red",
            ),
        )
    )
