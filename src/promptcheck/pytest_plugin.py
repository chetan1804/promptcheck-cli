"""pytest plugin: every case in a ``*.promptcheck.yaml`` file becomes a pytest test.

Registered through the ``pytest11`` entry point, so installing promptcheck is enough::

    pytest                                  # collects tests/**/*.promptcheck.yaml
    pytest --promptcheck-provider mock      # only run the mock provider
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from promptcheck.config import Suite, load_suite
from promptcheck.errors import ConfigError
from promptcheck.results import CaseResult
from promptcheck.runner import run_suite

SUFFIXES = (".promptcheck.yaml", ".promptcheck.yml")


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("promptcheck", "promptcheck LLM prompt tests")
    group.addoption(
        "--promptcheck-provider",
        action="append",
        default=None,
        metavar="ID",
        help="Only run this provider id from *.promptcheck.yaml suites (repeatable).",
    )
    group.addoption(
        "--promptcheck-prompt",
        action="append",
        default=None,
        metavar="NAME",
        help="Only run this prompt name from *.promptcheck.yaml suites (repeatable).",
    )
    group.addoption(
        "--promptcheck-no-cache",
        action="store_true",
        default=False,
        help="Do not read or write the promptcheck response cache.",
    )


def pytest_collect_file(parent: pytest.Collector, file_path: Path) -> pytest.Collector | None:
    if file_path.name.endswith(SUFFIXES):
        return PromptcheckFile.from_parent(parent, path=file_path)
    return None


class PromptcheckFile(pytest.File):
    """A suite file; yields one item per prompt × provider × test."""

    def collect(self) -> Iterator[pytest.Item]:
        try:
            suite = load_suite(self.path)
        except ConfigError as exc:
            raise self.CollectError(str(exc)) from None
        wanted_providers = self.config.getoption("promptcheck_provider")
        wanted_prompts = self.config.getoption("promptcheck_prompt")
        labels = [suite.case_label(case, i) for i, case in enumerate(suite.tests)]
        for prompt in suite.prompt_names:
            if wanted_prompts and prompt not in wanted_prompts:
                continue
            for provider in suite.provider_ids:
                if wanted_providers and provider not in wanted_providers:
                    continue
                for index, label in enumerate(labels):
                    name = label if labels.count(label) == 1 else f"#{index + 1} {label}"
                    yield PromptcheckItem.from_parent(
                        self,
                        name=f"{name}[{prompt}-{provider}]",
                        suite=suite,
                        prompt=prompt,
                        provider=provider,
                        index=index,
                    )


class PromptcheckFailure(Exception):
    """Raised by an item whose case failed; carries the result for reporting."""

    def __init__(self, result: CaseResult) -> None:
        super().__init__(result.description)
        self.result = result


class PromptcheckItem(pytest.Item):
    def __init__(
        self,
        *,
        suite: Suite,
        prompt: str,
        provider: str,
        index: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.suite = suite
        self.prompt = prompt
        self.provider = provider
        self.index = index

    def runtest(self) -> None:
        run = run_suite(
            self.suite,
            prompts=[self.prompt],
            providers=[self.provider],
            tests=[self.index],
            concurrency=1,
            cache=not self.config.getoption("promptcheck_no_cache"),
        )
        (result,) = run.results
        if result.output is not None:
            self.user_properties.append(("output", result.output))
        if not result.passed:
            raise PromptcheckFailure(result)

    def repr_failure(
        self,
        excinfo: pytest.ExceptionInfo[BaseException],
        style: Any = None,
    ) -> str | Any:
        if isinstance(excinfo.value, PromptcheckFailure):
            return format_failure(excinfo.value.result)
        return super().repr_failure(excinfo, style=style)

    def reportinfo(self) -> tuple[Path, int | None, str]:
        return self.path, None, f"promptcheck: {self.name}"


def _indent(text: str, prefix: str = "      ") -> str:
    return "\n".join(prefix + line for line in text.splitlines()) or prefix


def format_failure(result: CaseResult) -> str:
    """A readable explanation of why a case failed."""
    lines = [f"promptcheck case failed: {result.description} [{result.prompt} / {result.provider}]"]
    if result.vars:
        pairs = ", ".join(f"{k}={v!r}" for k, v in result.vars.items())
        lines.append(f"  vars: {pairs}")
    if result.rendered_prompt:
        lines += ["  prompt:", _indent(result.rendered_prompt)]
    if result.error is not None:
        lines.append(f"  error: {result.error}")
        return "\n".join(lines)
    lines += ["  output:", _indent(result.output or "")]
    lines.append("  assertions:")
    for assertion in result.assertions:
        mark = "PASS" if assertion.passed else "FAIL"
        message = f": {assertion.message}" if assertion.message else ""
        lines.append(f"    {mark} {assertion.type}{message}")
    return "\n".join(lines)
