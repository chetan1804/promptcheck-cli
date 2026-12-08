from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from promptcheck import load_suite, run_suite
from promptcheck.config import parse_suite
from promptcheck.errors import PromptcheckError
from promptcheck.runner import build_messages


def _status(run_result: object) -> dict[tuple[str, str], str]:
    from promptcheck.results import RunResult

    assert isinstance(run_result, RunResult)
    return {(r.prompt, r.description): r.status for r in run_result.results}


def test_run_suite_from_path(mock_suite_path: Path) -> None:
    result = run_suite(mock_suite_path)
    assert result.prompts == ["greet", "shout"]
    assert result.providers == ["mock"]
    assert _status(result) == {
        ("greet", "greets alice"): "pass",
        ("greet", "greets bob"): "fail",
        ("shout", "greets alice"): "fail",
        ("shout", "greets bob"): "fail",
    }
    assert result.summary.total == 4
    assert result.summary.passed == 1
    assert result.summary.failed == 3
    assert result.summary.pass_rate == 0.25
    assert not result.ok
    first = result.results[0]
    assert first.rendered_prompt == "Say hello to Alice"
    assert first.output == "Hello Alice, nice to meet you."
    assert [a.type for a in first.assertions] == ["max_length", "icontains"]


def test_filters(mock_suite_path: Path) -> None:
    suite = load_suite(mock_suite_path)
    result = run_suite(suite, prompts=["greet"], tests=[0])
    assert len(result.results) == 1
    assert result.ok


def test_unknown_filter(mock_suite_path: Path) -> None:
    with pytest.raises(PromptcheckError, match="unknown prompt"):
        run_suite(mock_suite_path, prompts=["nope"])
    with pytest.raises(PromptcheckError, match="unknown provider"):
        run_suite(mock_suite_path, providers=["nope"])


def test_template_error_becomes_case_error(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        """
        prompts: {p: "Hello {{missing}}"}
        providers: [{id: m, type: mock}]
        tests:
          - assert: [{type: contains, value: x}]
        """
    )
    result = run_suite(path)
    (case,) = result.results
    assert case.status == "error"
    assert "'missing' is undefined" in (case.error or "")
    assert result.summary.errors == 1
    assert result.summary.failed == 0


def test_build_messages_with_system() -> None:
    suite = parse_suite(
        "prompts: {p: {template: 'Hi {{n}}', system: 'Be {{tone}}'}}\ntests: [{}]\n"
    )
    messages = build_messages(suite.get_prompt("p"), {"n": "A", "tone": "kind"})
    assert messages == [
        {"role": "system", "content": "Be kind"},
        {"role": "user", "content": "Hi A"},
    ]


def test_empty_summary() -> None:
    from datetime import datetime, timezone

    from promptcheck.results import RunResult

    empty = RunResult(
        suite="s",
        started_at=datetime.now(timezone.utc),
        duration_ms=0,
        prompts=[],
        providers=[],
        results=[],
    )
    assert empty.summary.pass_rate == 0.0
    assert empty.ok
