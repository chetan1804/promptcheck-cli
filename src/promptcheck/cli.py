"""Command-line interface."""

from __future__ import annotations

import glob
import inspect
import io
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from promptcheck._version import __version__
from promptcheck.assertions import available_assertions
from promptcheck.config import Suite, load_suite
from promptcheck.diff import compute_diff
from promptcheck.errors import ConfigError, PromptcheckError
from promptcheck.metrics import compare_metrics
from promptcheck.providers import available_providers
from promptcheck.replay import resolve_replay
from promptcheck.report.html import render_html
from promptcheck.report.json_report import render_json
from promptcheck.report.table import render_baseline, render_diff, render_summary, render_table
from promptcheck.results import RunResult, load_report
from promptcheck.runner import (
    DEFAULT_CONCURRENCY,
    check_rendering,
    merge_runs,
    run_suite,
    select_tests,
)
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
SuitesArg = Annotated[
    list[str],
    typer.Argument(
        help="Suite files or glob patterns (e.g. 'evals/*.promptcheck.yaml').", show_default=False
    ),
]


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


def _fail(message: object, code: int = 2) -> NoReturn:
    err_console.print(f"[bold red]error:[/] {message}", highlight=False, soft_wrap=True)
    raise typer.Exit(code)


def _load(path: Path) -> Suite:
    try:
        return load_suite(path)
    except ConfigError as exc:
        _fail(exc)


def expand_suites(patterns: Sequence[str]) -> list[Path]:
    """Resolve suite arguments: glob patterns expand (sorted), plain paths pass through."""
    paths: list[Path] = []
    for pattern in patterns:
        if glob.has_magic(pattern):
            matches = sorted(glob.glob(pattern, recursive=True))
            if not matches:
                _fail(f"no suite files match {pattern!r}")
        else:
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if path not in paths:
                paths.append(path)
    return paths


def _load_all(patterns: Sequence[str]) -> list[Suite]:
    suites: list[Suite] = []
    problems: list[str] = []
    for path in expand_suites(patterns):
        try:
            suites.append(load_suite(path))
        except ConfigError as exc:
            problems.append(str(exc))
    if problems:
        _fail("\n".join(problems))
    return suites


@dataclass
class RunOptions:
    """CLI options shared by ``run`` and ``diff``."""

    prompts: list[str] | None = None
    providers: list[str] | None = None
    concurrency: int = DEFAULT_CONCURRENCY
    cache: bool | None = None
    cache_dir: Path | None = None
    tags: list[str] | None = None
    exclude_tags: list[str] | None = None
    replay_mode: str | None = None
    cassette_dir: Path | None = None
    min_pass_rate: float | None = None


def _narrow(wanted: list[str] | None, available: list[str], several: bool) -> list[str] | None:
    """With several suites, keep only the requested ids this suite has."""
    if not wanted or not several:
        return wanted
    return [w for w in wanted if w in available]


def _execute(suites: Sequence[Suite], options: RunOptions) -> RunResult:
    several = len(suites) > 1
    if several:
        for wanted, attr, what in (
            (options.prompts, "prompt_names", "prompt"),
            (options.providers, "provider_ids", "provider"),
        ):
            for name in wanted or []:
                if not any(name in getattr(suite, attr) for suite in suites):
                    _fail(f"unknown {what} {name!r}: no suite defines it")
    plans: list[tuple[Suite, list[str] | None, list[str] | None, list[int]]] = []
    total = 0
    try:
        for suite in suites:
            prompts = _narrow(options.prompts, suite.prompt_names, several)
            providers = _narrow(options.providers, suite.provider_ids, several)
            if several and (prompts == [] or providers == []):
                continue  # the filter does not apply to this suite
            tests = select_tests(suite, tags=options.tags, exclude_tags=options.exclude_tags)
            plans.append((suite, prompts, providers, tests))
            total += (
                len(prompts or suite.prompt_names)
                * len(providers or suite.provider_ids)
                * len(tests)
            )
        runs: list[tuple[Suite, RunResult]] = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=err_console,
            transient=True,
        ) as progress:
            task = progress.add_task("Running", total=total)
            for suite, prompts, providers, tests in plans:
                progress.update(task, description=f"Running {suite.name}")
                replay = resolve_replay(
                    suite, mode=options.replay_mode, cassette_dir=options.cassette_dir
                )
                run_result = run_suite(
                    suite,
                    prompts=prompts,
                    providers=providers,
                    tests=tests,
                    concurrency=options.concurrency,
                    cache=options.cache,
                    cache_dir=options.cache_dir,
                    on_result=lambda _result: progress.advance(task),
                    replay=replay,
                    min_pass_rate=options.min_pass_rate,
                )
                runs.append((suite, run_result))
        if not runs:
            _fail("nothing to run: the --prompt/--provider filters match no suite")
        return merge_runs(runs, min_pass_rate=options.min_pass_rate)
    except PromptcheckError as exc:
        _fail(exc)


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
        err_console.print(f"[bold red]error:[/] {exc}", soft_wrap=True)
        raise typer.Exit(1) from None
    for path in written:
        console.print(f"[green]created[/] {path}")
    suite_file = written[0]
    console.print(
        f"\nNext: [bold]promptcheck run {suite_file} --provider mock[/] "
        "(or --provider ollama with `ollama pull llama3.2`)"
    )


@app.command()
def validate(suites: SuitesArg) -> None:
    """Check suite files without calling any model: schema, files, and every case's templates.

    Exits 2 if any suite has a problem.
    """
    failed = False
    for path in expand_suites(suites):
        try:
            loaded = load_suite(path)
        except ConfigError as exc:
            err_console.print(f"[bold red]error:[/] {exc}", highlight=False, soft_wrap=True)
            failed = True
            continue
        problems = check_rendering(loaded)
        if problems:
            failed = True
            err_console.print(
                f"[bold red]error:[/] {path}: {len(problems)} rendering problem(s):",
                highlight=False,
                soft_wrap=True,
            )
            for problem in problems:
                err_console.print(f"  - {problem}", highlight=False, soft_wrap=True)
            continue
        runs = len(loaded.prompts) * len(loaded.providers) * len(loaded.tests)
        console.print(
            f"[green]✓[/] {path} is valid: {len(loaded.prompts)} prompt(s), "
            f"{len(loaded.providers)} provider(s), {len(loaded.tests)} test(s) → {runs} run(s)"
        )
    if failed:
        raise typer.Exit(2)


def _summary_line(doc: str | None) -> str:
    """The first paragraph of a docstring on one line, without reST literal markup."""
    paragraph = inspect.cleandoc(doc or "").split("\n\n", 1)[0]
    return " ".join(paragraph.split()).replace("``", "")


@app.command("list-assertions")
def list_assertions() -> None:
    """List every registered assertion type (built-in and from installed plugins)."""
    table = Table(title="Assertion types", title_style="bold")
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Description")
    for name, registered in sorted(available_assertions().items()):
        table.add_row(name, _summary_line(registered.fn.__doc__))
    console.print(table)


@app.command("list-providers")
def list_providers() -> None:
    """List every registered provider type."""
    table = Table(title="Provider types", title_style="bold")
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Class")
    table.add_column("Description")
    for name, cls in sorted(available_providers().items()):
        table.add_row(name, cls.__qualname__, _summary_line(cls.__doc__))
    console.print(table)


class ReplayMode(str, Enum):
    auto = "auto"
    record = "record"
    replay = "replay"
    off = "off"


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
CacheOpt = Annotated[
    bool | None,
    typer.Option(
        "--cache/--no-cache",
        help="Use the response cache. Default: on, except while replaying a cassette.",
        show_default=False,
    ),
]
CacheDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--cache-dir", help="Cache directory (default .promptcheck/cache).", file_okay=False
    ),
]
ReplayModeOpt = Annotated[
    ReplayMode | None,
    typer.Option(
        "--replay-mode",
        help="llm-replay mode (needs promptcheck-cli[replay]). Overrides LLM_REPLAY_MODE "
        "and the suite's replay: block.",
        show_default=False,
    ),
]
CassetteDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--cassette-dir",
        help="Directory for cassettes (overrides LLM_REPLAY_DIR).",
        file_okay=False,
    ),
]
TagOpt = Annotated[
    list[str] | None,
    typer.Option("--tag", "-t", help="Only run cases with this tag (repeatable; any matches)."),
]
ExcludeTagOpt = Annotated[
    list[str] | None,
    typer.Option("--exclude-tag", "-T", help="Skip cases with this tag (repeatable)."),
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
    suites: SuitesArg,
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
    cache: CacheOpt = None,
    cache_dir: CacheDirOpt = None,
    tag: TagOpt = None,
    exclude_tag: ExcludeTagOpt = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option(
            "--min-pass-rate",
            min=0.0,
            max=1.0,
            help="Pass if every prompt × provider reaches this pass rate (thresholds.pass_rate).",
        ),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", help="Earlier JSON report to compare against.", dir_okay=False),
    ] = None,
    max_drop: Annotated[
        float,
        typer.Option(
            "--max-drop",
            min=0.0,
            max=1.0,
            help="Largest allowed drop against --baseline (0.05 = 5 points; ×5 for 1–5 scores).",
        ),
    ] = 0.0,
    replay_mode: ReplayModeOpt = None,
    cassette_dir: CassetteDirOpt = None,
) -> None:
    """Run one or more suites and report the results.

    Exits 1 if any test fails, or, when the suite sets [b]thresholds[/b] (or --min-pass-rate is
    given), if a threshold is not met; also if a metric drops more than --max-drop below
    --baseline. Exits 2 for configuration errors and replay misses.

    [b]table[/b] prints to the terminal. [b]json[/b] prints to stdout unless --out is given.
    [b]html[/b] writes promptcheck-report.html unless --out is given.
    """
    loaded = _load_all(suites)
    previous = None
    if baseline is not None:
        try:
            previous = load_report(baseline)
        except PromptcheckError as exc:
            _fail(exc)
    result = _execute(
        loaded,
        RunOptions(
            prompts=prompt,
            providers=provider,
            concurrency=concurrency,
            cache=cache,
            cache_dir=cache_dir,
            tags=tag,
            exclude_tags=exclude_tag,
            replay_mode=replay_mode.value if replay_mode else None,
            cassette_dir=cassette_dir,
            min_pass_rate=min_pass_rate,
        ),
    )
    if previous is not None:
        result.baseline = compare_metrics(
            result.metrics, previous.metrics, max_drop=max_drop, source=str(baseline)
        )

    def terminal(target: Console) -> None:
        render_table(result, target)
        if result.baseline is not None:
            render_baseline(result.baseline, target)

    if output is OutputFormat.json:
        document = render_json(result)
        if out is None:
            typer.echo(document, nl=False)
        else:
            _write(out, document)
            render_summary(result, console)
    elif output is OutputFormat.html:
        terminal(console)
        _write(out or DEFAULT_HTML_OUT, render_html(result))
    else:
        terminal(console)
        if out is not None:
            recorder = Console(record=True, width=120, file=io.StringIO())
            terminal(recorder)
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
    cache: CacheOpt = None,
    cache_dir: CacheDirOpt = None,
    tag: TagOpt = None,
    exclude_tag: ExcludeTagOpt = None,
    replay_mode: ReplayModeOpt = None,
    cassette_dir: CassetteDirOpt = None,
) -> None:
    """Compare two prompts test by test. Exits 1 if the candidate has any regression."""
    if base == candidate:
        err_console.print("[bold red]error:[/] --base and --candidate must be different prompts")
        raise typer.Exit(2)
    loaded = _load(suite)
    result = _execute(
        [loaded],
        RunOptions(
            prompts=[base, candidate],
            providers=provider,
            concurrency=concurrency,
            cache=cache,
            cache_dir=cache_dir,
            tags=tag,
            exclude_tags=exclude_tag,
            replay_mode=replay_mode.value if replay_mode else None,
            cassette_dir=cassette_dir,
        ),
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
