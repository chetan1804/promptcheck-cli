"""Single-file HTML report: inline CSS and JS, no external assets."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import jinja2

from promptcheck._version import __version__
from promptcheck.results import RunResult


@dataclass(frozen=True)
class MatrixRow:
    prompt: str
    provider: str
    passed: int
    total: int

    @property
    def rate(self) -> float:
        return self.passed / self.total if self.total else 0.0


def _matrix(run: RunResult) -> list[MatrixRow]:
    rows: list[MatrixRow] = []
    for prompt in run.prompts:
        for provider in run.providers:
            cases = [r for r in run.results if r.prompt == prompt and r.provider == provider]
            if cases:
                rows.append(
                    MatrixRow(prompt, provider, sum(1 for c in cases if c.passed), len(cases))
                )
    return rows


def _template() -> jinja2.Template:
    source = (
        resources.files("promptcheck.report")
        .joinpath("templates")
        .joinpath("report.html.j2")
        .read_text(encoding="utf-8")
    )
    env = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined)
    return env.from_string(source)


def render_html(run: RunResult) -> str:
    """Render ``run`` as a standalone HTML document."""
    return _template().render(run=run, s=run.summary, matrix=_matrix(run), version=__version__)
