"""v0.2 CLI and pytest features: several suites, list commands, deep validation, usage
columns, and threshold gating in pytest."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from promptcheck.cli import app, expand_suites
from promptcheck.config import parse_suite
from promptcheck.runner import check_rendering, merge_runs, run_suite

cli = CliRunner()


def _suite(answer: str, *, provider: str = "m", extra: str = "") -> str:
    return (
        "prompts: {p: 'Q {{ q }}'}\n"
        f"providers:\n  - id: {provider}\n    type: mock\n"
        f"    default_response: {answer}\n"
        "    responses:\n"
        "      - match: tokens\n"
        f"        output: {answer}\n"
        "        usage: {prompt_tokens: 7, completion_tokens: 3, total_tokens: 10}\n"
        "tests:\n"
        "  - {description: a, vars: {q: x}, assert: [{type: equals, value: ok}]}\n"
        "  - {description: b, vars: {q: tokens}, assert: [{type: equals, value: ok}]}\n" + extra
    )


@pytest.fixture
def suites(tmp_path: Path) -> Path:
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "one.promptcheck.yaml").write_text(_suite("ok"))
    (evals / "two.promptcheck.yaml").write_text(_suite("ok", provider="n"))
    (evals / "bad.promptcheck.yaml").write_text(_suite("nope"))
    return evals


# --------------------------------------------------------------------------- several suites


def test_expand_suites(suites: Path) -> None:
    pattern = str(suites / "*.promptcheck.yaml")
    names = [p.name for p in expand_suites([pattern, str(suites / "one.promptcheck.yaml")])]
    assert names == ["bad.promptcheck.yaml", "one.promptcheck.yaml", "two.promptcheck.yaml"]


def test_run_several_suites(suites: Path) -> None:
    pattern = str(suites / "[ot]*.promptcheck.yaml")
    result = cli.invoke(app, ["run", pattern, "-f", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["suite"] == "one.promptcheck.yaml, two.promptcheck.yaml"
    assert data["summary"]["total"] == 4
    assert [r["suite"] for r in data["results"]] == ["one.promptcheck.yaml"] * 2 + [
        "two.promptcheck.yaml"
    ] * 2
    assert data["providers"] == ["m", "n"]
    assert data["metrics"]["tokens"]["total_tokens"] == 20
    assert {g["suite"] for g in data["metrics"]["groups"]} == {
        "one.promptcheck.yaml",
        "two.promptcheck.yaml",
    }

    table = cli.invoke(app, ["run", pattern])
    assert "one › a" in table.output
    assert "Tokens" in table.output
    assert "20 tokens" in table.output

    every = cli.invoke(app, ["run", str(suites / "*.promptcheck.yaml")])
    assert every.exit_code == 1
    assert "4 passed, 2 failed" in every.output


def test_provider_filter_across_suites(suites: Path) -> None:
    pattern = str(suites / "[ot]*.promptcheck.yaml")
    result = cli.invoke(app, ["run", pattern, "-p", "n", "-f", "json"])
    assert result.exit_code == 0, result.output
    assert {r["provider"] for r in json.loads(result.output)["results"]} == {"n"}
    result = cli.invoke(app, ["run", pattern, "-p", "zzz"])
    assert result.exit_code == 2
    assert "unknown provider 'zzz': no suite defines it" in result.output
    result = cli.invoke(app, ["run", pattern, "-p", "m", "-P", "zzz"])
    assert result.exit_code == 2


def test_run_errors(suites: Path) -> None:
    result = cli.invoke(app, ["run", str(suites / "*.nothing")])
    assert result.exit_code == 2
    assert "no suite files match" in result.output
    (suites / "broken.promptcheck.yaml").write_text("prompts: 3\n")
    result = cli.invoke(app, ["run", str(suites / "*.promptcheck.yaml")])
    assert result.exit_code == 2
    assert "broken.promptcheck.yaml" in result.output


def test_merged_thresholds_apply_per_suite(write_suite: Callable[..., Path]) -> None:
    gated = parse_suite(_suite("nope", extra="thresholds: {pass_rate: 0.0}\n"))
    plain = parse_suite(_suite("ok", provider="n"))
    runs = [(s, run_suite(s, cache=False)) for s in (gated, plain)]
    merged = merge_runs(runs)
    assert merged.gated
    assert merged.ok  # the gated suite meets its 0.0 gate; the plain suite passes
    assert [(c.group, c.required) for c in merged.thresholds or []] == [
        ("suite: p × m", 0.0),
        ("suite: p × n", 1.0),  # suites without thresholds must pass every case
    ]
    failing_plain = parse_suite(_suite("nope", provider="n"))
    mixed = merge_runs([runs[0], (failing_plain, run_suite(failing_plain, cache=False))])
    assert not mixed.ok
    assert set(merged.prompt_metadata) == {"suite: p"}
    assert merge_runs(runs[:1]) is runs[0][1]
    strict = merge_runs(runs, min_pass_rate=1.0)
    assert not strict.ok
    with pytest.raises(Exception, match="no suites to merge"):
        merge_runs([])


# --------------------------------------------------------------------------- list / validate


def test_list_commands() -> None:
    assertions = cli.invoke(app, ["list-assertions"], terminal_width=200)
    assert assertions.exit_code == 0
    for name in ("contains", "json_path", "tool_called", "llm_judge"):
        assert name in assertions.output
    providers = cli.invoke(app, ["list-providers"], terminal_width=200)
    assert providers.exit_code == 0
    for name in ("openai_compat", "mock", "litellm", "MockProvider"):
        assert name in providers.output


RENDER_SUITE = """
prompts:
  good: "Q {{ q }}"
  strict: "Q {{ q }} {{ missing }}"
providers: [{id: m, type: mock}]
tests:
  - description: fine
    vars: {q: x}
    assert: [{type: json_path, path: $.a, equals: "{{ q }}"}]
  - description: broken option
    vars: {q: x}
    assert: [{type: contains, value: "{{ nothing }}"}]
"""


def test_check_rendering() -> None:
    problems = check_rendering(parse_suite(RENDER_SUITE))
    assert len(problems) == 3
    assert problems[0].startswith("prompt 'strict', test 'fine': ")
    assert "missing" in problems[0]
    assert problems[2].startswith("test 'broken option', assertion 'contains': ")


def test_validate_renders_templates(write_suite: Callable[..., Path], suites: Path) -> None:
    broken = write_suite(RENDER_SUITE)
    result = cli.invoke(app, ["validate", str(broken)])
    assert result.exit_code == 2
    assert "rendering problem(s)" in " ".join(result.output.split())
    assert "'nothing' is undefined" in result.output

    result = cli.invoke(app, ["validate", str(suites / "*.promptcheck.yaml")])
    assert result.exit_code == 0, result.output
    assert " ".join(result.output.split()).count("is valid") == 3

    (suites / "zz.promptcheck.yaml").write_text("prompts: 3\n")
    result = cli.invoke(app, ["validate", str(suites / "*.promptcheck.yaml")])
    assert result.exit_code == 2
    assert " ".join(result.output.split()).count("is valid") == 3


# --------------------------------------------------------------------------- pytest gating


GATED = """
prompts: {p: "{{ q }}"}
providers:
  - id: m
    type: mock
    responses: [{match: good, output: ok}]
    default_response: bad
tests:
  - {description: one, vars: {q: good}, assert: [{type: equals, value: ok}]}
  - {description: two, vars: {q: good}, assert: [{type: equals, value: ok}]}
  - {description: three, vars: {q: nope}, assert: [{type: equals, value: ok}]}
"""


@pytest.fixture(autouse=True)
def _inner_ini(pytester: pytest.Pytester) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")


def test_pytest_thresholds_gate(pytester: pytest.Pytester) -> None:
    (pytester.path / "gate.promptcheck.yaml").write_text(GATED + "thresholds: {pass_rate: 0.6}\n")
    result = pytester.runpytest("-q", "-rx")
    result.assert_outcomes(passed=3, xfailed=1)
    result.stdout.fnmatch_lines(["*gated by thresholds*"])

    result = pytester.runpytest("-q", "--promptcheck-min-pass-rate", "0.9")
    result.assert_outcomes(passed=2, xfailed=1, failed=1)
    result.stdout.fnmatch_lines(["*promptcheck thresholds not met:*", "*pass_rate 0.6667*"])


def test_pytest_min_pass_rate_without_suite_thresholds(pytester: pytest.Pytester) -> None:
    (pytester.path / "plain.promptcheck.yaml").write_text(GATED)
    pytester.runpytest("-q").assert_outcomes(passed=2, failed=1)
    result = pytester.runpytest("-q", "--promptcheck-min-pass-rate", "0.5")
    result.assert_outcomes(passed=3, xfailed=1)


def test_pytest_runs_each_suite_once(pytester: pytest.Pytester) -> None:
    (pytester.path / "s.promptcheck.yaml").write_text(GATED)
    (pytester.path / "conftest.py").write_text(
        "import promptcheck.pytest_plugin as plugin\n"
        "calls = []\n"
        "original = plugin.run_suite\n"
        "def counting(*args, **kwargs):\n"
        "    calls.append(kwargs['only'])\n"
        "    return original(*args, **kwargs)\n"
        "plugin.run_suite = counting\n"
        "def pytest_sessionfinish(session):\n"
        "    print('RUNS', len(calls), sorted(len(c) for c in calls))\n"
    )
    result = pytester.runpytest("-q", "-s", "-k", "one or two", "--promptcheck-cache-dir", "c")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*RUNS 1 [[]2[]]*"])
