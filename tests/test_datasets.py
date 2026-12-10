"""tests_file datasets, ``expected``, templated assertion options and tags."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from promptcheck.cli import app
from promptcheck.config import load_suite, parse_suite
from promptcheck.datasets import DatasetError, load_dataset, to_case
from promptcheck.errors import ConfigError, PromptcheckError
from promptcheck.report.html import render_html
from promptcheck.report.table import render_table
from promptcheck.runner import run_suite, select_tests

HEADER = """
prompts: {p: "Route: {{ question }}"}
providers:
  - id: m
    type: mock
    responses:
      - {match: "rent|budget", output: '{"route": "budget"}'}
    default_response: '{"route": "chat"}'
"""


def _write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- loading


def test_jsonl(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "cases.jsonl",
        '{"question": "pay rent", "expected": "budget", "tags": ["money"]}\n'
        "\n"
        '{"description": "hi", "vars": {"question": "hello"}, "extra": 1}\n',
    )
    first, second = load_dataset("cases.jsonl", tmp_path)
    assert first.case == {
        "expected": "budget",
        "tags": ["money"],
        "vars": {"question": "pay rent"},
        "description": "cases.jsonl row 1",
    }
    assert (first.row, first.line, second.row, second.line) == (1, 1, 2, 3)
    assert second.case["vars"] == {"extra": 1, "question": "hello"}


def test_yaml_list_and_mapping_forms(tmp_path: Path) -> None:
    _write(tmp_path, "a.yaml", "- question: one\n- question: two\n  description: second\n")
    _write(tmp_path, "b.yml", "tests:\n  - {question: three}\n")
    rows = load_dataset("a.yaml", tmp_path)
    assert [r.case["description"] for r in rows] == ["a.yaml row 1", "second"]
    assert [r.line for r in rows] == [1, 2]
    (row,) = load_dataset("b.yml", tmp_path)
    assert row.case["vars"] == {"question": "three"}
    assert row.line == 2


def test_csv(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "cases.csv",
        "description,question,expected,tags,amount\n"
        "rent,pay rent,budget,money; core ,12\n"
        ",,,,\n"
        ',"multi\nline",,,\n',
    )
    first, second = load_dataset("cases.csv", tmp_path)
    assert first.case == {
        "description": "rent",
        "tags": ["money", "core"],
        "expected": "budget",
        "vars": {"question": "pay rent", "amount": "12"},
    }
    assert first.line == 2
    assert second.case == {
        "vars": {"question": "multi\nline", "amount": ""},
        "description": "cases.csv row 2",
    }
    assert second.line == 4


def test_to_case_keeps_bad_vars_for_validation() -> None:
    assert to_case({"vars": "oops", "x": 1}) == {"vars": "oops"}


@pytest.mark.parametrize(
    ("name", "text", "error", "line"),
    [
        ("a.txt", "", "unsupported dataset type", None),
        ("a.jsonl", '{"a": 1}\n{oops\n', "invalid JSON", 2),
        ("a.jsonl", "[1]\n", "each line must be a JSON object", 1),
        ("a.jsonl", "\n\n", "dataset contains no test cases", None),
        ("a.yaml", "a: [", "YAML syntax error", 1),
        ("a.yaml", "a: 1\n", "must be a list of test cases", 1),
        ("a.yaml", "- 3\n", "each test case must be a mapping", 1),
        ("a.yaml", "", "dataset contains no test cases", None),
        ("a.csv", "", "dataset contains no test cases", None),
        ("a.csv", "q,,x\n1,2,3\n", "header column 2 has no name", 1),
        ("a.csv", "q\n1,2\n", "more cells than the header", 2),
    ],
)
def test_dataset_errors(tmp_path: Path, name: str, text: str, error: str, line: int | None) -> None:
    _write(tmp_path, name, text)
    with pytest.raises(DatasetError, match=error) as info:
        load_dataset(name, tmp_path)
    assert info.value.line == line


def test_missing_dataset(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="cannot read dataset"):
        load_dataset("nope.csv", tmp_path)


# --------------------------------------------------------------------------- suites


def test_suite_merges_inline_and_file_cases(tmp_path: Path) -> None:
    _write(tmp_path, "cases.csv", "question,expected,tags\npay rent,budget,money\nhello,chat,\n")
    suite = parse_suite(
        HEADER + "tests_file: cases.csv\ntests:\n  - vars: {question: inline}\n",
        base_dir=tmp_path,
    )
    assert [c.description for c in suite.tests] == [None, "cases.csv row 1", "cases.csv row 2"]
    assert suite.tests[1].tags == ["money"]
    assert suite.tests_file == ["cases.csv"]


def test_suite_with_only_a_tests_file(tmp_path: Path) -> None:
    _write(tmp_path, "a.jsonl", '{"question": "a"}\n')
    _write(tmp_path, "b.jsonl", '{"question": "b"}\n')
    suite = parse_suite(HEADER + "tests_file: [a.jsonl, b.jsonl]\n", base_dir=tmp_path)
    assert [c.vars for c in suite.tests] == [{"question": "a"}, {"question": "b"}]


def test_dataset_problems_point_at_the_file(tmp_path: Path) -> None:
    _write(tmp_path, "bad.jsonl", '{"question": "a"}\n{"question": "b", "repeat": 0}\n')
    with pytest.raises(ConfigError) as info:
        parse_suite(HEADER + "tests_file: bad.jsonl\n", base_dir=tmp_path)
    (issue,) = info.value.issues
    assert (
        issue.format()
        == "bad.jsonl row 2, repeat (line 2): Input should be greater than or equal to 1"
    )

    _write(tmp_path, "broken.jsonl", "{oops\n")
    with pytest.raises(ConfigError) as info:
        parse_suite(HEADER + "tests_file: [broken.jsonl]\n", base_dir=tmp_path)
    assert info.value.issues[0].format().startswith("broken.jsonl (line 1): invalid JSON")

    with pytest.raises(ConfigError) as info:
        parse_suite(HEADER + "tests_file:\n  - missing.csv\n", base_dir=tmp_path)
    assert (
        info.value.issues[0]
        .format()
        .startswith("tests_file[0] (line 10): missing.csv: cannot read dataset")
    )
    with pytest.raises(ConfigError) as info:
        parse_suite(HEADER + "tests_file: missing.csv\n", base_dir=tmp_path)
    assert info.value.issues[0].location == "tests_file"


def test_bad_tests_file_values_are_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="tests_file"):
        parse_suite(HEADER + "tests_file: [3]\ntests: [{}]\n", base_dir=tmp_path)
    with pytest.raises(ConfigError, match="tests"):
        parse_suite(HEADER + "tests_file: []\n", base_dir=tmp_path)


# --------------------------------------------------------------------------- running


SUITE = (
    HEADER
    + """
tests_file: cases.csv
defaults:
  assert:
    - {type: json_path, path: $.route, equals: "{{ expected }}"}
tests:
  - description: templated assertion options
    vars: {question: "pay rent"}
    expected: budget
    tags: [smoke]
    assert:
      - {type: contains, value: "{{ expected }}"}
"""
)


@pytest.fixture
def dataset_suite(tmp_path: Path) -> Path:
    _write(
        tmp_path,
        "cases.csv",
        "description,question,expected,tags\n"
        "rent,pay rent,budget,money;core\n"
        "greeting,hello,chat,core\n"
        "wrong,hello there,budget,money\n",
    )
    return _write(tmp_path, "suite.promptcheck.yaml", SUITE)


def test_run_dataset_suite(dataset_suite: Path) -> None:
    run = run_suite(dataset_suite, cache=False)
    by_name = {r.description: r for r in run.results}
    assert by_name["rent"].passed
    assert by_name["greeting"].passed
    wrong = by_name["wrong"]
    assert not wrong.passed
    assert wrong.failures[0].message == "$.route: 'chat' != 'budget'"
    assert wrong.expected == "budget"
    assert wrong.tags == ["money"]
    templated = by_name["templated assertion options"]
    assert [a.passed for a in templated.assertions] == [True, True]

    data = json.loads(run.model_dump_json())["results"]
    assert data[0]["tags"] == ["smoke"]
    assert data[0]["expected"] == "budget"

    html = render_html(run)
    assert '<option value="money">money</option>' in html
    assert 'data-tags="money core"' in html
    assert "<h3>Expected</h3>" in html

    console = Console(file=io.StringIO(), width=200, color_system=None)
    render_table(run, console)
    assert "rent [money, core]" in console.file.getvalue()  # type: ignore[attr-defined]


def test_expected_in_prompt_templates(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        "prompts: {p: 'Answer {{ expected.answer }} for {{ q }}'}\n"
        "providers: [{id: m, type: mock}]\n"
        "tests:\n"
        "  - vars: {q: x}\n"
        "    expected: {answer: 42}\n"
        "    assert: [{type: contains, value: '{{ expected.answer }}'}]\n"
    )
    (result,) = run_suite(path, cache=False).results
    assert result.rendered_prompt == "Answer 42 for x"
    assert result.passed


def test_select_tests(dataset_suite: Path) -> None:
    suite = load_suite(dataset_suite)
    assert select_tests(suite) == [0, 1, 2, 3]
    assert select_tests(suite, tags=["money"]) == [1, 3]
    assert select_tests(suite, tags=["money", "smoke"]) == [0, 1, 3]
    assert select_tests(suite, exclude_tags=["core"]) == [0, 3]
    assert select_tests(suite, [1, 2], tags=["core"], exclude_tags=["money"]) == [2]
    with pytest.raises(PromptcheckError, match="test index 9 is out of range"):
        select_tests(suite, [9])
    assert [r.description for r in run_suite(suite, tags=["core"], cache=False).results] == [
        "rent",
        "greeting",
    ]


def test_cli_tags(dataset_suite: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["run", str(dataset_suite), "-t", "core", "-f", "json"])
    assert result.exit_code == 0, result.output
    data: dict[str, Any] = json.loads(result.output)
    assert data["summary"]["total"] == 2
    result = runner.invoke(app, ["run", str(dataset_suite), "--exclude-tag", "core"])
    assert result.exit_code == 1
    assert "1 passed, 1 failed" in result.output


def test_pytest_tags(pytester: pytest.Pytester, dataset_suite: Path) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    for source in dataset_suite.parent.iterdir():
        if source.is_file():
            (pytester.path / source.name).write_text(source.read_text())
    result = pytester.runpytest("--promptcheck-tag", "core", "-q")
    result.assert_outcomes(passed=2)
    result = pytester.runpytest("--promptcheck-exclude-tag", "core", "-q")
    result.assert_outcomes(passed=1, failed=1)
