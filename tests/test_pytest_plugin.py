from __future__ import annotations

import pytest

from promptcheck.pytest_plugin import format_failure
from promptcheck.results import CaseResult

SUITE = """
prompts:
  v1: "Classify: {{msg}}"
  v2: "Label: {{msg}}"
providers:
  - id: mock
    type: mock
    responses:
      - {match: "Classify: .*refund", output: billing}
      - {match: "Label: .*refund", output: "Billing department"}
    default_response: other
  - id: other-mock
    type: mock
    default_response: billing
tests:
  - description: refund request
    vars: {msg: I want a refund}
    assert:
      - {type: equals, value: billing}
  - description: refund request
    vars: {msg: Refund me now}
    assert:
      - {type: equals, value: billing}
"""


@pytest.fixture(autouse=True)
def _inner_ini(pytester: pytest.Pytester) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")


def _write(pytester: pytest.Pytester, name: str, text: str) -> None:
    (pytester.path / name).write_text(text, encoding="utf-8")


@pytest.fixture
def suite_file(pytester: pytest.Pytester) -> None:
    _write(pytester, "support.promptcheck.yaml", SUITE)


def test_collects_items(pytester: pytest.Pytester, suite_file: None) -> None:
    result = pytester.runpytest("--collect-only", "-q")
    result.stdout.fnmatch_lines(
        [
            "support.promptcheck.yaml::#1 refund request[[]v1-mock[]]",
            "support.promptcheck.yaml::#2 refund request[[]v1-mock[]]",
            "support.promptcheck.yaml::#1 refund request[[]v1-other-mock[]]",
            "*8 tests collected*",
        ]
    )


def test_runs_and_reports_readable_failures(pytester: pytest.Pytester, suite_file: None) -> None:
    result = pytester.runpytest("--promptcheck-provider", "mock", "--promptcheck-no-cache")
    result.assert_outcomes(passed=2, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*promptcheck case failed: refund request [[]v2 / mock[]]*",
            "*FAIL equals: expected 'billing', got 'Billing department'*",
        ]
    )


def test_prompt_filter(pytester: pytest.Pytester, suite_file: None) -> None:
    result = pytester.runpytest("--promptcheck-prompt", "v1", "--promptcheck-provider", "mock")
    result.assert_outcomes(passed=2)


def test_keyword_selection(pytester: pytest.Pytester, suite_file: None) -> None:
    result = pytester.runpytest("-k", "v2 and other")
    result.assert_outcomes(passed=2)


def test_invalid_suite_is_a_collection_error(pytester: pytest.Pytester) -> None:
    _write(
        pytester, "bad.promptcheck.yml", "prompts: {p: hi}\ntests:\n  - assert: [{type: nope}]\n"
    )
    result = pytester.runpytest()
    result.stdout.fnmatch_lines(["*tests[[]0[]].assert[[]0[]].type (line 3)*unknown assertion*"])
    assert result.ret == pytest.ExitCode.INTERRUPTED


def test_other_yaml_files_ignored(pytester: pytest.Pytester) -> None:
    pytester.makefile(".yaml", config="prompts: {p: hi}\n")
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.NO_TESTS_COLLECTED


def test_errors_are_reported(pytester: pytest.Pytester) -> None:
    _write(
        pytester,
        "err.promptcheck.yaml",
        "prompts: {p: 'Hi {{nobody}}'}\nproviders: [{id: m, type: mock}]\ntests: [{}]\n",
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*error: template variable error: 'nobody' is undefined*"])


def test_junit_records_output(pytester: pytest.Pytester, suite_file: None) -> None:
    pytester.runpytest("--junitxml=report.xml", "--promptcheck-provider", "other-mock")
    xml = (pytester.path / "report.xml").read_text(encoding="utf-8")
    assert 'name="output" value="billing"' in xml


def test_python_test_failures_use_default_repr(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_x():\n    assert 1 == 2\n")
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)


def test_format_failure_minimal() -> None:
    text = format_failure(CaseResult(prompt="p", provider="m", test_index=0, description="d"))
    assert text.splitlines() == [
        "promptcheck case failed: d [p / m]",
        "  output:",
        "      ",
        "  assertions:",
    ]
