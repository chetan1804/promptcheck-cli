"""The shipped examples must stay valid and behave as documented without calling a model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from promptcheck import load_suite, run_suite
from promptcheck.diff import compute_diff
from promptcheck.report.json_report import render_json
from promptcheck.runner import check_rendering, merge_runs

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SUITES = sorted(EXAMPLES.rglob("*.promptcheck.yaml"))
#: The v0.1.0 examples: each compares a local Ollama model with a mock provider.
CLASSIC = [
    p for p in SUITES if p.parent.name in {"support-classifier", "json-extraction", "prompt-diff"}
]
WITH_MOCK = [p for p in SUITES if "mock" in load_suite(p).provider_ids]
FINPILOT = EXAMPLES / "finpilot_style"


def _id(path: Path) -> str:
    return f"{path.parent.name}/{path.name.split('.')[0]}"


def test_examples_exist() -> None:
    assert sorted({p.parent.name for p in SUITES}) == [
        "finpilot_style",
        "json-extraction",
        "litellm",
        "prompt-diff",
        "receipt-images",
        "support-classifier",
    ]
    assert len(CLASSIC) == 3


@pytest.mark.parametrize("path", CLASSIC, ids=_id)
def test_classic_example_uses_local_defaults(path: Path) -> None:
    suite = load_suite(path)
    assert set(suite.provider_ids) == {"ollama", "mock"}
    ollama = suite.get_provider("ollama")
    assert ollama.base_url == "http://localhost:11434/v1"
    assert ollama.model == "llama3.2"


@pytest.mark.parametrize("path", SUITES, ids=_id)
def test_example_is_valid_and_local_by_default(path: Path) -> None:
    suite = load_suite(path)
    assert check_rendering(suite) == []
    for provider in suite.providers:
        if provider.type != "mock":
            assert provider.base_url is not None
            assert provider.base_url.startswith("http://localhost:11434")
            assert provider.model.endswith("llama3.2")


@pytest.mark.parametrize("path", [p for p in WITH_MOCK if p.parent.name != "prompt-diff"], ids=_id)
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


def test_finpilot_example_passes_offline_from_its_cassettes() -> None:
    suites = [load_suite(p) for p in sorted(FINPILOT.glob("*.promptcheck.yaml"))]
    assert all(s.replay is not None and s.replay.mode == "replay" for s in suites)
    runs = [(s, run_suite(s)) for s in suites]  # replay settings come from the suites
    merged = merge_runs(runs)
    assert merged.ok, [(r.description, r.failures, r.error) for r in merged.results if not r.passed]
    assert merged.gated
    router = next(run for suite, run in runs if suite.name == "router.promptcheck.yaml")
    report = json.loads(render_json(router))
    assert report["prompt_metadata"]["router"] == {
        "owner": "finpilot-routing",
        "reviewed": "2026-11-30",
        "version": 3,
        "description": "Routes one user question to a FinPilot skill.",
    }
    greeting = next(r for r in router.results if r.description == "greeting")
    assert greeting.pass_rate == pytest.approx(2 / 3, abs=1e-3)  # the recorded flaky answer
    assert {tag for r in router.results for tag in r.tags} == {"core", "safety", "edge"}
    assert merged.metrics.tokens.total_tokens > 0
