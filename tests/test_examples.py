"""The shipped examples must stay valid and behave as documented with the mock provider."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptcheck import load_suite, run_suite
from promptcheck.diff import compute_diff

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SUITES = sorted(EXAMPLES.rglob("*.promptcheck.yaml"))


def test_examples_exist() -> None:
    assert len(SUITES) == 3


@pytest.mark.parametrize("path", SUITES, ids=lambda p: p.parent.name)
def test_example_is_valid_and_uses_local_defaults(path: Path) -> None:
    suite = load_suite(path)
    assert set(suite.provider_ids) == {"ollama", "mock"}
    ollama = suite.get_provider("ollama")
    assert ollama.base_url == "http://localhost:11434/v1"
    assert ollama.model == "llama3.2"


@pytest.mark.parametrize(
    "path", [p for p in SUITES if p.parent.name != "prompt-diff"], ids=lambda p: p.parent.name
)
def test_example_passes_with_mock(path: Path) -> None:
    result = run_suite(path, providers=["mock"], cache=False)
    assert result.ok, [(r.description, r.failures, r.error) for r in result.results if not r.passed]


def test_diff_example_story() -> None:
    run = run_suite(
        EXAMPLES / "prompt-diff" / "spam.promptcheck.yaml", providers=["mock"], cache=False
    )
    diff = compute_diff(run, "v1", "v2")
    assert [e.description for e in diff.regressions] == ["legitimate invoice"]
    assert sorted(e.description for e in diff.fixes) == ["bank phishing", "promo offer"]
