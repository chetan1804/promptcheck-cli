from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from promptcheck import __version__
from promptcheck.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output


def test_init_creates_files_and_runs(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", str(tmp_path)])
    assert result.exit_code == 0, result.output
    suite = tmp_path / "example.promptcheck.yaml"
    assert suite.exists()
    assert (tmp_path / "prompts" / "sentiment_v1.txt").exists()

    again = runner.invoke(app, ["init", str(tmp_path)])
    assert again.exit_code == 1
    assert "refusing to overwrite" in again.output
    assert runner.invoke(app, ["init", str(tmp_path), "--force"]).exit_code == 0

    run = runner.invoke(app, ["run", str(suite), "--provider", "mock"])
    assert run.exit_code == 0, run.output
    assert "6 passed" in run.output


def test_validate_ok(mock_suite_path: Path) -> None:
    result = runner.invoke(app, ["validate", str(mock_suite_path)])
    assert result.exit_code == 0
    assert "is valid" in result.output
    assert "4 run(s)" in result.output


def test_validate_reports_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("prompts: {p: hi}\ntests:\n  - assert: [{type: nope}]\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(bad)])
    assert result.exit_code == 2
    assert "tests[0].assert[0].type" in result.output
    assert "line 3" in result.output


def test_run_failing_suite_exits_1(mock_suite_path: Path) -> None:
    result = runner.invoke(app, ["run", str(mock_suite_path)])
    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert "1 passed" in result.output


@pytest.mark.parametrize("flag", ["--prompt", "-P"])
def test_run_prompt_filter(mock_suite_path: Path, flag: str) -> None:
    result = runner.invoke(app, ["run", str(mock_suite_path), flag, "greet", "-p", "mock"])
    assert result.exit_code == 1
    assert "shout" not in result.output


def test_run_unknown_provider(mock_suite_path: Path) -> None:
    result = runner.invoke(app, ["run", str(mock_suite_path), "--provider", "zzz"])
    assert result.exit_code == 2
    assert "unknown provider" in result.output


def test_run_with_concurrency_and_no_cache(mock_suite_path: Path) -> None:
    result = runner.invoke(
        app, ["run", str(mock_suite_path), "--concurrency", "2", "--no-cache", "-P", "greet"]
    )
    assert result.exit_code == 1
    assert "1 passed" in result.output


def test_run_rejects_zero_concurrency(mock_suite_path: Path) -> None:
    result = runner.invoke(app, ["run", str(mock_suite_path), "-c", "0"])
    assert result.exit_code == 2


DIFF_SUITE = """\
prompts:
  v1: "V1: {{q}}"
  v2: "V2: {{q}}"
  v3: "V3: {{q}}"
providers:
  - id: mock
    type: mock
    responses:
      - {match: "V1: (a|b)$", output: good}
      - {match: "V2: (a|c)$", output: good}
      - {match: "V3: (a|b|c)$", output: good}
    default_response: bad
tests:
  - {description: a, vars: {q: a}, assert: [{type: equals, value: good}]}
  - {description: b, vars: {q: b}, assert: [{type: equals, value: good}]}
  - {description: c, vars: {q: c}, assert: [{type: equals, value: good}]}
"""


@pytest.fixture
def diff_suite(tmp_path: Path) -> Path:
    path = tmp_path / "diff.yaml"
    path.write_text(DIFF_SUITE, encoding="utf-8")
    return path


def test_diff_regression_exits_1(diff_suite: Path) -> None:
    result = runner.invoke(app, ["diff", str(diff_suite), "--base", "v1", "--candidate", "v2"])
    assert result.exit_code == 1
    assert "REGRESSION" in result.output
    assert "FIXED" in result.output
    assert "1 regression(s), 1 fix(es)" in result.output


def test_diff_without_regression_exits_0(diff_suite: Path, tmp_path: Path) -> None:
    out = tmp_path / "diff.txt"
    result = runner.invoke(
        app,
        ["diff", str(diff_suite), "-b", "v1", "-n", "v3", "--changes-only", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert "pass → pass" not in result.output
    assert "0 regression(s), 1 fix(es)" in out.read_text(encoding="utf-8")


def test_diff_json(diff_suite: Path, tmp_path: Path) -> None:
    result = runner.invoke(app, ["diff", str(diff_suite), "-b", "v1", "-n", "v2", "-f", "json"])
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["kind"] == "promptcheck.diff"
    out = tmp_path / "d.json"
    runner.invoke(
        app, ["diff", str(diff_suite), "-b", "v1", "-n", "v2", "-f", "json", "-o", str(out)]
    )
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["regressions"] == 1


def test_diff_same_prompt_rejected(diff_suite: Path) -> None:
    result = runner.invoke(app, ["diff", str(diff_suite), "-b", "v1", "-n", "v1"])
    assert result.exit_code == 2
    assert "must be different" in result.output


def test_diff_unknown_prompt(diff_suite: Path) -> None:
    result = runner.invoke(app, ["diff", str(diff_suite), "-b", "v1", "-n", "nope"])
    assert result.exit_code == 2
    assert "unknown prompt" in result.output


def test_run_json_to_stdout(mock_suite_path: Path) -> None:
    result = runner.invoke(app, ["run", str(mock_suite_path), "--output", "json"])
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["summary"]["total"] == 4


def test_run_json_to_file(mock_suite_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports" / "r.json"
    result = runner.invoke(app, ["run", str(mock_suite_path), "-f", "json", "-o", str(out)])
    assert result.exit_code == 1
    assert json.loads(out.read_text(encoding="utf-8"))["kind"] == "promptcheck.run"
    assert "1 passed" in result.output


def test_run_html(mock_suite_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "r.html"
    result = runner.invoke(app, ["run", str(mock_suite_path), "-f", "html", "-o", str(out)])
    assert result.exit_code == 1
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["run", str(mock_suite_path), "-f", "html"])
    assert (tmp_path / "promptcheck-report.html").exists()


def test_run_table_to_file(mock_suite_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "r.txt"
    runner.invoke(app, ["run", str(mock_suite_path), "-o", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "greets alice" in text
    assert "\x1b[" not in text


def test_python_dash_m() -> None:
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "promptcheck", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert __version__ in completed.stdout
