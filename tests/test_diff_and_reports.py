from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from rich.console import Console

from promptcheck import run_suite
from promptcheck.diff import Change, classify, compute_diff
from promptcheck.errors import PromptcheckError
from promptcheck.report import render_diff, render_html, render_json, render_table
from promptcheck.results import RunResult

DIFF_SUITE = """
prompts:
  v1: "V1: {{q}}"
  v2: "V2: {{q}}"
providers:
  - id: mock
    type: mock
    responses:
      - {match: "V1: (a|b)$", output: good}
      - {match: "V2: (a|c)$", output: good}
      - {match: "V2: e$", output: "<script>alert(1)</script>"}
    default_response: bad
tests:
  - {description: a, vars: {q: a}, assert: [{type: equals, value: good}]}
  - {description: b, vars: {q: b}, assert: [{type: equals, value: good}]}
  - {description: c, vars: {q: c}, assert: [{type: equals, value: good}]}
  - {description: d, vars: {q: d}, assert: [{type: equals, value: good}]}
  - {description: e, vars: {q: e}, assert: [{type: equals, value: good}]}
"""


@pytest.fixture
def diff_run(write_suite: Callable[..., Path]) -> RunResult:
    return run_suite(write_suite(DIFF_SUITE, "diff.promptcheck.yaml"), cache=False)


@pytest.mark.parametrize(
    ("base", "candidate", "expected"),
    [
        (True, True, Change.STILL_PASSING),
        (True, False, Change.REGRESSION),
        (False, True, Change.FIX),
        (False, False, Change.STILL_FAILING),
    ],
)
def test_classify(base: bool, candidate: bool, expected: Change) -> None:
    assert classify(base, candidate) is expected


def test_compute_diff_categories(diff_run: RunResult) -> None:
    diff = compute_diff(diff_run, "v1", "v2")
    changes = {e.description: e.change for e in diff.entries}
    assert changes == {
        "a": Change.STILL_PASSING,
        "b": Change.REGRESSION,
        "c": Change.FIX,
        "d": Change.STILL_FAILING,
        "e": Change.STILL_FAILING,
    }
    s = diff.summary
    assert (s.total, s.regressions, s.fixes, s.still_passing, s.still_failing) == (5, 1, 1, 1, 2)
    assert s.base_pass_rate == 0.4
    assert s.candidate_pass_rate == 0.4
    assert not diff.ok
    assert [e.description for e in diff.regressions] == ["b"]
    assert [e.description for e in diff.fixes] == ["c"]
    regression = diff.regressions[0]
    assert regression.base_output == "good"
    assert regression.candidate_output == "bad"
    assert regression.candidate_failures == ["equals: expected 'good', got 'bad'"]


def test_diff_reversed_has_no_fix_regression_swap(diff_run: RunResult) -> None:
    diff = compute_diff(diff_run, "v2", "v1")
    assert [e.description for e in diff.regressions] == ["c"]
    assert [e.description for e in diff.fixes] == ["b"]


def test_diff_includes_error_failures(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        'prompts: {v1: "ok", v2: "{{missing}}"}\n'
        "providers: [{id: m, type: mock, default_response: ok}]\n"
        "tests: [{assert: [{type: equals, value: ok}]}]\n"
    )
    diff = compute_diff(run_suite(path), "v1", "v2")
    (entry,) = diff.entries
    assert entry.change is Change.REGRESSION
    assert entry.candidate_status == "error"
    assert entry.candidate_failures[0].startswith("error: template variable error")


def test_diff_unknown_prompt(diff_run: RunResult) -> None:
    with pytest.raises(PromptcheckError, match="'v3' is not in this run"):
        compute_diff(diff_run, "v1", "v3")


def test_diff_skips_unpaired_results(diff_run: RunResult) -> None:
    partial = diff_run.model_copy(
        update={"results": [r for r in diff_run.results if r.test_index != 0 or r.prompt == "v1"]}
    )
    assert len(compute_diff(partial, "v1", "v2").entries) == 4


def test_empty_diff_summary(diff_run: RunResult) -> None:
    empty = diff_run.model_copy(update={"results": []})
    diff = compute_diff(empty, "v1", "v2")
    assert diff.summary.total == 0
    assert diff.summary.base_pass_rate == 0.0
    assert diff.ok


def test_json_run_report_schema(diff_run: RunResult) -> None:
    data = json.loads(render_json(diff_run))
    assert data["schema_version"] == 1
    assert data["kind"] == "promptcheck.run"
    assert set(data) >= {
        "promptcheck_version",
        "suite",
        "started_at",
        "duration_ms",
        "prompts",
        "providers",
        "results",
        "summary",
    }
    first = data["results"][0]
    assert set(first) == {
        "prompt",
        "provider",
        "test_index",
        "description",
        "vars",
        "rendered_prompt",
        "output",
        "latency_ms",
        "cached",
        "error",
        "assertions",
        "passed",
    }
    assert set(first["assertions"][0]) == {"type", "passed", "message", "score"}
    assert data["summary"] == {
        "total": 10,
        "passed": 4,
        "failed": 6,
        "errors": 0,
        "pass_rate": 0.4,
    }


def test_json_diff_report_schema(diff_run: RunResult) -> None:
    data = json.loads(render_json(compute_diff(diff_run, "v1", "v2")))
    assert data["kind"] == "promptcheck.diff"
    assert data["base"] == "v1"
    assert data["candidate"] == "v2"
    assert data["entries"][1]["change"] == "regression"
    assert data["summary"]["regressions"] == 1


def test_html_report_is_self_contained_and_escaped(diff_run: RunResult) -> None:
    html = render_html(diff_run)
    assert html.startswith("<!DOCTYPE html>")
    # no external assets of any kind
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", html)
    assert "<link" not in html
    # summary cards and filters
    assert ">Pass rate<" in html
    assert 'data-status="fail"' in html
    assert 'id="f-search"' in html
    assert "By prompt and provider" in html
    # model output is escaped, never injected as markup
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert html.count('class="case-group"') == 10


def test_html_single_prompt_hides_matrix(write_suite: Callable[..., Path]) -> None:
    path = write_suite("prompts: {p: hi}\nproviders: [{id: m, type: mock}]\ntests: [{}]\n")
    html = render_html(run_suite(path))
    assert "By prompt and provider" not in html
    assert "No assertions ran." in html


def test_html_shows_errors_and_scores(diff_run: RunResult) -> None:
    from promptcheck.assertions import AssertionResult

    case = diff_run.results[0].model_copy(
        update={
            "error": "boom happened",
            "output": None,
            "latency_ms": None,
            "assertions": [AssertionResult(type="llm_judge", passed=True, score=4.0)],
        }
    )
    html = render_html(diff_run.model_copy(update={"results": [case]}))
    assert "boom happened" in html
    assert "score 4.0" in html


def _console() -> Console:
    return Console(record=True, width=160, file=__import__("io").StringIO())


def test_render_table_and_hide_passed(diff_run: RunResult) -> None:
    console = _console()
    cached = diff_run.results[0].model_copy(update={"cached": True})
    run = diff_run.model_copy(update={"results": [cached, *diff_run.results[1:]]})
    render_table(run, console, show_passed=False)
    text = console.export_text()
    assert "FAIL" in text
    assert "PASS" not in text
    assert "4 passed, 6 failed" in text


def test_render_diff_text(diff_run: RunResult) -> None:
    console = _console()
    render_diff(compute_diff(diff_run, "v1", "v2"), console)
    text = console.export_text()
    assert "REGRESSION" in text
    assert "FIXED" in text
    assert "fixed equals" in text
    assert "1 regression(s), 1 fix(es), 1 still passing, 2 still failing" in text
    assert "pass rate 40% → 40%" in text
    assert text.index("REGRESSION") < text.index("FIXED")

    quiet = _console()
    render_diff(compute_diff(diff_run, "v1", "v2"), quiet, show_unchanged=False)
    assert "pass → pass" not in quiet.export_text()
