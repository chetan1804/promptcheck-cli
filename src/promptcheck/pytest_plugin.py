"""pytest plugin: every case in a ``*.promptcheck.yaml`` file becomes a pytest test.

Registered through the ``pytest11`` entry point, so installing promptcheck is enough::

    pytest                                        # collects **/*.promptcheck.yaml
    pytest --promptcheck-provider mock            # only run the mock provider
    pytest --promptcheck-tag smoke                # only cases tagged smoke
    pytest --promptcheck-replay-mode replay       # replay cassettes, never call a model

Each suite file runs once, when its first selected test runs, so a replay cassette sees one
run and repeats share a block. When the suite sets ``thresholds:`` (or
``--promptcheck-min-pass-rate`` is given) a ``[thresholds]`` test decides the outcome and
failing cases are reported as xfail.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from promptcheck.config import Suite, Thresholds, load_suite
from promptcheck.errors import ConfigError, PromptcheckError
from promptcheck.metrics import with_min_pass_rate
from promptcheck.replay import MODES, resolve_replay
from promptcheck.results import CaseResult, RunResult
from promptcheck.runner import run_suite, select_tests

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
        "--promptcheck-tag",
        action="append",
        default=None,
        metavar="TAG",
        help="Only run cases with this tag (repeatable; any tag matches).",
    )
    group.addoption(
        "--promptcheck-exclude-tag",
        action="append",
        default=None,
        metavar="TAG",
        help="Skip cases with this tag (repeatable).",
    )
    group.addoption(
        "--promptcheck-no-cache",
        action="store_true",
        default=False,
        help="Do not read or write the promptcheck response cache.",
    )
    group.addoption(
        "--promptcheck-cache-dir",
        default=None,
        metavar="DIR",
        help="Response cache directory (default .promptcheck/cache).",
    )
    group.addoption(
        "--promptcheck-replay-mode",
        choices=MODES,
        default=None,
        help="llm-replay mode for suites (overrides --llm-replay-mode, LLM_REPLAY_MODE and the "
        "suite's replay: block). Needs promptcheck-cli[replay].",
    )
    group.addoption(
        "--promptcheck-min-pass-rate",
        type=float,
        default=None,
        metavar="RATE",
        help="Gate each prompt × provider on this pass rate instead of failing on any case.",
    )


def pytest_collect_file(parent: pytest.Collector, file_path: Path) -> pytest.Collector | None:
    if file_path.name.endswith(SUFFIXES):
        return PromptcheckFile.from_parent(parent, path=file_path)
    return None


class PromptcheckFile(pytest.File):
    """A suite file; yields one item per prompt × provider × test (plus ``[thresholds]``)."""

    suite: Suite
    _run: RunResult | None = None
    _run_error: str | None = None

    def collect(self) -> Iterator[pytest.Item]:
        try:
            self.suite = suite = load_suite(self.path)
        except ConfigError as exc:
            raise self.CollectError(str(exc)) from None
        wanted_providers = self.config.getoption("promptcheck_provider")
        wanted_prompts = self.config.getoption("promptcheck_prompt")
        labels = [suite.case_label(case, i) for i, case in enumerate(suite.tests)]
        selected = select_tests(
            suite,
            tags=self.config.getoption("promptcheck_tag"),
            exclude_tags=self.config.getoption("promptcheck_exclude_tag"),
        )
        produced = False
        for prompt in suite.prompt_names:
            if wanted_prompts and prompt not in wanted_prompts:
                continue
            for provider in suite.provider_ids:
                if wanted_providers and provider not in wanted_providers:
                    continue
                for index in selected:
                    label = labels[index]
                    name = label if labels.count(label) == 1 else f"#{index + 1} {label}"
                    produced = True
                    yield PromptcheckItem.from_parent(
                        self,
                        name=f"{name}[{prompt}-{provider}]",
                        suite=suite,
                        prompt=prompt,
                        provider=provider,
                        index=index,
                    )
        if produced and self.thresholds is not None:
            yield ThresholdsItem.from_parent(self, name="[thresholds]")

    @property
    def thresholds(self) -> Thresholds | None:
        return with_min_pass_rate(
            self.suite.thresholds, self.config.getoption("promptcheck_min_pass_rate")
        )

    def _replay_mode(self) -> str | None:
        mode = self.config.getoption("promptcheck_replay_mode") or self.config.getoption(
            "llm_replay_mode", None
        )
        return None if mode is None else str(mode)

    def _cassette_dir(self) -> Path | None:
        directory = self.config.getoption("llm_replay_dir", None)
        return None if directory is None else Path(self.config.rootpath) / directory

    def ensure_run(self) -> RunResult:
        """Run every selected case of this file once; later calls reuse the result."""
        if self._run is not None:
            return self._run
        if self._run_error is not None:
            pytest.fail(self._run_error, pytrace=False)
        items = [
            item
            for item in self.session.items
            if isinstance(item, PromptcheckItem) and item.parent is self
        ]
        only = {(i.prompt, i.provider, i.index) for i in items}
        no_cache = self.config.getoption("promptcheck_no_cache")
        try:
            self._run = run_suite(
                self.suite,
                prompts=sorted({i.prompt for i in items}, key=self.suite.prompt_names.index),
                providers=sorted({i.provider for i in items}, key=self.suite.provider_ids.index),
                tests=sorted({i.index for i in items}),
                only=only,
                cache=False if no_cache else None,
                cache_dir=self.config.getoption("promptcheck_cache_dir"),
                replay=resolve_replay(
                    self.suite, mode=self._replay_mode(), cassette_dir=self._cassette_dir()
                ),
                min_pass_rate=self.config.getoption("promptcheck_min_pass_rate"),
            )
        except PromptcheckError as exc:
            self._run_error = f"promptcheck could not run {self.path.name}: {exc}"
            pytest.fail(self._run_error, pytrace=False)
        return self._run


class PromptcheckFailure(Exception):
    """Raised by an item whose case failed; carries the result for reporting."""

    def __init__(self, result: CaseResult) -> None:
        super().__init__(result.description)
        self.result = result


class PromptcheckItem(pytest.Item):
    parent: PromptcheckFile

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
        run = self.parent.ensure_run()
        result = next(
            r
            for r in run.results
            if (r.prompt, r.provider, r.test_index) == (self.prompt, self.provider, self.index)
        )
        if result.output is not None:
            self.user_properties.append(("output", result.output))
        if result.passed:
            return
        if run.gated and result.error is None:
            pytest.xfail(f"failed, but gated by thresholds: {format_failure(result)}")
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


class ThresholdsFailure(Exception):
    pass


class ThresholdsItem(pytest.Item):
    """Passes when every threshold of the suite is met (checked on the cases that ran)."""

    parent: PromptcheckFile

    def runtest(self) -> None:
        run = self.parent.ensure_run()
        failed = run.failed_thresholds
        if failed:
            raise ThresholdsFailure(
                "promptcheck thresholds not met:\n"
                + "\n".join(f"  - {check.message}" for check in failed)
            )

    def repr_failure(
        self,
        excinfo: pytest.ExceptionInfo[BaseException],
        style: Any = None,
    ) -> str | Any:
        if isinstance(excinfo.value, ThresholdsFailure):
            return str(excinfo.value)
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
