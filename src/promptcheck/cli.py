"""Command-line interface."""

from __future__ import annotations

import io
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn

from promptcheck._version import __version__
from promptcheck.config import Suite, load_suite
from promptcheck.diff import compute_diff
from promptcheck.errors import ConfigError, PromptcheckError
from promptcheck.report.html import render_html
from promptcheck.report.json_report import render_json
from promptcheck.report.table import render_diff, render_summary, render_table
from promptcheck.results import RunResult
from promptcheck.runner import DEFAULT_CONCURRENCY, run_suite
from promptcheck.scaffold import write_example

app = typer.Typer(
    name="promptcheck",
    help="pytest-style regression testing for LLM prompts.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()
err_console = Console(stderr=True)

SuiteArg = Annotated[Path, typer.Argument(help="Path to a suite YAML file.", show_default=False)]


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"promptcheck {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
        ),
    ] = False,
) -> None:
    """pytest-style regression testing for LLM prompts."""


def _load(path: Path) -> Suite:
    try:
        return load_suite(path)
    except ConfigError as exc:
        err_console.print(f"[bold red]error:[/] {exc}", highlight=False)
        raise typer.Exit(2) from None


def _execute(
    suite: Suite,
    *,
    prompts: list[str] | None,
    providers: list[str] | None,
    concurrency: int,
    no_cache: bool,
) -> RunResult:
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=err_console,
            transient=True,
        ) as progress:
            total = (
                len(prompts or suite.prompts) * len(providers or suite.providers) * len(suite.tests)
            )
            task = progress.add_task(f"Running {suite.name}", total=total)
            return run_suite(
                suite,
                prompts=prompts,
                providers=providers,
                concurrency=concurrency,
                cache=not no_cache,
                on_result=lambda _result: progress.advance(task),
            )
    except PromptcheckError as exc:
        err_console.print(f"[bold red]error:[/] {exc}", highlight=False)
        raise typer.Exit(2) from None


@app.command()
def init(
    directory: Annotated[Path, typer.Argument(help="Where to create the example suite.")] = Path(
        "."
    ),
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing files.")] = False,
) -> None:
    """Create an example suite and a prompts/ folder."""
    try:
        written = write_example(directory, force=force)
    except FileExistsError as exc:
        err_console.print(f"[bold red]error:[/] {exc}")
        raise typer.Exit(1) from None
    for path in written:
        console.print(f"[green]created[/] {path}")
    suite_file = written[0]
    console.print(
        f"\nNext: [bold]promptcheck run {suite_file} --provider mock[/] "
        "(or --provider ollama with `ollama pull llama3.2`)"
    )


@app.command()
def validate(suite: SuiteArg) -> None:
    """Check a suite file for errors without calling any model."""
    loaded = _load(suite)
    runs = len(loaded.prompts) * len(loaded.providers) * len(loaded.tests)
    console.print(
        f"[green]✓[/] {suite} is valid: {len(loaded.prompts)} prompt(s), "
        f"{len(loaded.providers)} provider(s), {len(loaded.tests)} test(s) → {runs} run(s)"
    )


class OutputFormat(str, Enum):
    table = "table"
    json = "json"
    html = "html"


class DiffFormat(str, Enum):
    table = "table"
    json = "json"


ProviderOpt = Annotated[
    list[str] | None,
    typer.Option("--provider", "-p", help="Only run this provider id (repeatable)."),
]
ConcurrencyOpt = Annotated[
    int, typer.Option("--concurrency", "-c", min=1, help="Max model requests in flight.")
]
NoCacheOpt = Annotated[
    bool, typer.Option("--no-cache", help="Ignore and do not write .promptcheck/cache.")
]
OutOpt = Annotated[
    Path | None,
    typer.Option("--out", "-o", help="Write the report to this file.", dir_okay=False),
]

DEFAULT_HTML_OUT = Path("promptcheck-report.html")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    err_console.print(f"[green]wrote[/] {path}")


@app.command()
def run(
    suite: SuiteArg,
    provider: ProviderOpt = None,
    prompt: Annotated[
        list[str] | None,
        typer.Option("--prompt", "-P", help="Only run this prompt name (repeatable)."),
    ] = None,
    output: Annotated[
        OutputFormat, typer.Option("--output", "-f", help="Report format.")
    ] = OutputFormat.table,
    out: OutOpt = None,
    concurrency: ConcurrencyOpt = DEFAULT_CONCURRENCY,
    no_cache: NoCacheOpt = False,
) -> None:
    """Run a suite and report the results. Exits 1 if any test fails.

    [b]table[/b] prints to the terminal. [b]json[/b] prints to stdout unless --out is given.
    [b]html[/b] writes promptcheck-report.html unless --out is given.
    """
    loaded = _load(suite)
    result = _execute(
        loaded, prompts=prompt, providers=provider, concurrency=concurrency, no_cache=no_cache
    )
    if output is OutputFormat.json:
        document = render_json(result)
        if out is None:
            typer.echo(document, nl=False)
        else:
            _write(out, document)
            render_summary(result, console)
    elif output is OutputFormat.html:
        render_table(result, console)
        _write(out or DEFAULT_HTML_OUT, render_html(result))
    else:
        render_table(result, console)
        if out is not None:
            recorder = Console(record=True, width=120, file=io.StringIO())
            render_table(result, recorder)
            _write(out, recorder.export_text())
    if not result.ok:
        raise typer.Exit(1)


@app.command()
def diff(
    suite: SuiteArg,
    base: Annotated[str, typer.Option("--base", "-b", help="Baseline prompt name.")],
    candidate: Annotated[str, typer.Option("--candidate", "-n", help="New prompt name.")],
    provider: ProviderOpt = None,
    output: Annotated[
        DiffFormat, typer.Option("--output", "-f", help="Report format.")
    ] = DiffFormat.table,
    out: OutOpt = None,
    changes_only: Annotated[
        bool, typer.Option("--changes-only", help="Hide tests whose outcome did not change.")
    ] = False,
    concurrency: ConcurrencyOpt = DEFAULT_CONCURRENCY,
    no_cache: NoCacheOpt = False,
) -> None:
    """Compare two prompts test by test. Exits 1 if the candidate has any regression."""
    if base == candidate:
        err_console.print("[bold red]error:[/] --base and --candidate must be different prompts")
        raise typer.Exit(2)
    loaded = _load(suite)
    result = _execute(
        loaded,
        prompts=[base, candidate],
        providers=provider,
        concurrency=concurrency,
        no_cache=no_cache,
    )
    comparison = compute_diff(result, base, candidate)
    if output is DiffFormat.json:
        document = render_json(comparison)
        if out is None:
            typer.echo(document, nl=False)
        else:
            _write(out, document)
    else:
        render_diff(comparison, console, show_unchanged=not changes_only)
        if out is not None:
            recorder = Console(record=True, width=120, file=io.StringIO())
            render_diff(comparison, recorder, show_unchanged=not changes_only)
            _write(out, recorder.export_text())
    if not comparison.ok:
        raise typer.Exit(1)
