"""Rich terminal output."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.text import Text

from promptcheck.diff import Change, DiffResult
from promptcheck.results import CaseResult, RunResult

_STATUS_STYLE = {"pass": "bold green", "fail": "bold red", "error": "bold yellow"}
_STATUS_LABEL = {"pass": "PASS", "fail": "FAIL", "error": "ERROR"}


def _details(result: CaseResult) -> str:
    if result.error is not None:
        return result.error
    return "\n".join(f"{a.type}: {a.message}" for a in result.failures)


def render_table(run: RunResult, console: Console, *, show_passed: bool = True) -> None:
    """Print one row per case and a summary line."""
    table = Table(title=f"promptcheck · {run.suite}", title_style="bold", expand=False)
    table.add_column("Prompt", style="cyan", no_wrap=True)
    table.add_column("Provider", style="magenta", no_wrap=True)
    table.add_column("Test")
    table.add_column("Status", justify="center", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)
    table.add_column("Details", overflow="fold")
    for result in run.results:
        if result.passed and not show_passed:
            continue
        latency = "-" if result.latency_ms is None else f"{result.latency_ms:.0f} ms"
        if result.cached:
            latency += " (cache)"
        status = result.status
        table.add_row(
            result.prompt,
            result.provider,
            result.description,
            Text(_STATUS_LABEL[status], style=_STATUS_STYLE[status]),
            latency,
            _details(result),
        )
    console.print(table)
    render_summary(run, console)


def render_summary(run: RunResult, console: Console) -> None:
    s = run.summary
    style = "green" if run.ok else "red"
    console.print(
        Text.assemble(
            (f"{s.passed} passed", "green"),
            ", ",
            (f"{s.failed} failed", "red" if s.failed else "dim"),
            ", ",
            (f"{s.errors} errors", "yellow" if s.errors else "dim"),
            f" · {s.total} total · ",
            (f"{s.pass_rate:.0%} pass rate", style),
            f" · {run.duration_ms / 1000:.2f}s",
        )
    )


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
