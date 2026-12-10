"""repeat, metrics, thresholds and baseline comparison."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from promptcheck.assertions import AssertionResult
from promptcheck.cache import ResponseCache
from promptcheck.cli import app
from promptcheck.config import Thresholds, parse_suite
from promptcheck.errors import ConfigError, PromptcheckError
from promptcheck.metrics import (
    compare_metrics,
    compute_metrics,
    evaluate_thresholds,
    percentile,
    with_min_pass_rate,
)
from promptcheck.results import Attempt, CaseResult, RunResult, load_report
from promptcheck.runner import run_suite
from promptcheck.types import Usage
from tests.helpers import FakeServer, chat_response

cli = CliRunner()


def _case(
    passed: bool = True,
    *,
    prompt: str = "p",
    provider: str = "m",
    tags: list[str] | None = None,
    latency: float | None = 10.0,
    score: float | None = None,
    **extra: Any,
) -> CaseResult:
    assertion = AssertionResult(
        type="llm_judge" if score else "contains", passed=passed, score=score
    )
    return CaseResult(
        prompt=prompt,
        provider=provider,
        test_index=0,
        description="d",
        latency_ms=latency,
        assertions=[assertion],
        tags=tags or [],
        **extra,
    )


def _run(cases: list[CaseResult], **extra: Any) -> RunResult:
    return RunResult(
        suite="s",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        duration_ms=1,
        prompts=["p"],
        providers=["m"],
        results=cases,
        **extra,
    )


# --------------------------------------------------------------------------- metrics


def test_percentile() -> None:
    assert percentile([], 0.95) is None
    assert percentile([5], 0.95) == 5
    values = list(range(1, 101))
    assert percentile(values, 0.5) == 50
    assert percentile(values, 0.95) == 95
    assert percentile([3, 1, 2], 0.0) == 1


def test_compute_metrics() -> None:
    usage = Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    cases = [
        _case(True, tags=["a"], score=5.0, usage=usage, cost_usd=0.001, cached=True),
        _case(False, tags=["a", "b"], score=2.0, latency=30.0, usage=usage, cost_usd=0.002),
        _case(True, provider="other", latency=None),
    ]
    metrics = compute_metrics(cases)
    assert (metrics.total, metrics.passed, metrics.pass_rate) == (3, 2, 0.6667)
    assert metrics.latency_p50_ms == 10.0
    assert metrics.latency_p95_ms == 30.0
    assert metrics.per_tag["a"].pass_rate == 0.5
    assert metrics.per_tag["b"].pass_rate == 0.0
    judge = metrics.assertions["llm_judge"]
    assert (judge.count, judge.mean_score, judge.min_score, judge.pass_rate) == (2, 3.5, 2.0, 0.5)
    assert metrics.assertions["contains"].mean_score is None
    assert metrics.tokens.total_tokens == 10
    assert metrics.cost_usd == 0.003
    assert metrics.cached == 1
    assert [(g.provider, g.total, g.label) for g in metrics.groups] == [
        ("m", 2, "p × m"),
        ("other", 1, "p × other"),
    ]
    empty = compute_metrics([])
    assert (empty.pass_rate, empty.cost_usd, empty.latency_p95_ms) == (0.0, None, None)


def test_metrics_use_every_attempt() -> None:
    attempts = [
        Attempt(output="x", latency_ms=10, assertions=[AssertionResult(type="t", passed=True)]),
        Attempt(output="y", latency_ms=50, assertions=[AssertionResult(type="t", passed=False)]),
    ]
    case = _case(True, attempts=attempts, pass_rate=0.5, min_pass_rate=0.5)
    metrics = compute_metrics([case])
    assert metrics.assertions["t"].count == 2
    assert metrics.latency_p95_ms == 50
    assert metrics.groups[0].suite == ""
    assert metrics.groups[0].model_copy(update={"suite": "x"}).label == "x: p × m"


# --------------------------------------------------------------------------- thresholds


def test_evaluate_thresholds() -> None:
    cases = [
        _case(True, tags=["core"], score=4.0),
        _case(False, tags=["core"], score=3.0, latency=900.0),
        _case(True, provider="other", tags=["rare"]),
    ]
    thresholds = Thresholds.model_validate(
        {
            "pass_rate": 0.5,
            "per_tag": {"core": 0.6, "rare": 1.0, "absent": 1.0},
            "assertions": {
                "llm_judge": {"mean_score": 3.5, "min_score": 3.5, "pass_rate": 0.5},
            },
            "latency_p95_ms": 500,
        }
    )
    checks = {(c.group, c.name): c for c in evaluate_thresholds(cases, thresholds)}
    assert checks[("p × m", "pass_rate")].passed
    assert not checks[("p × m", "per_tag.core")].passed
    assert checks[("p × other", "per_tag.rare")].passed
    assert ("p × m", "per_tag.absent") not in checks
    assert checks[("p × m", "assertions.llm_judge.mean_score")].passed
    assert not checks[("p × m", "assertions.llm_judge.min_score")].passed
    assert checks[("p × m", "assertions.llm_judge.pass_rate")].passed
    assert ("p × other", "assertions.llm_judge.mean_score") not in checks
    latency = checks[("p × m", "latency_p95_ms")]
    assert not latency.passed
    assert latency.message == "p × m: latency_p95_ms 900 (required ≤ 500)"
    assert checks[("p × m", "pass_rate")].message == "p × m: pass_rate 0.5 (required ≥ 0.5)"


def test_threshold_without_data_fails() -> None:
    (check,) = evaluate_thresholds([_case(latency=None)], Thresholds(latency_p95_ms=100))
    assert not check.passed
    assert "n/a" in check.message


def test_with_min_pass_rate() -> None:
    assert with_min_pass_rate(None, None) is None
    assert with_min_pass_rate(None, 0.8) == Thresholds(pass_rate=0.8)
    base = Thresholds(pass_rate=0.5, latency_p95_ms=100)
    assert with_min_pass_rate(base, 0.9) == Thresholds(pass_rate=0.9, latency_p95_ms=100)


@pytest.mark.parametrize(
    ("block", "error"),
    [
        ("thresholds: {pass_rate: 2}", "less than or equal to 1"),
        ("thresholds: {per_tag: {a: 1.5}}", "per_tag rates must be between 0 and 1: a"),
        ("thresholds: {assertions: {nope: {mean_score: 1}}}", "unknown assertion type"),
        ("thresholds: {latency_p95_ms: 0}", "greater than 0"),
        ("thresholds: {other: 1}", "Extra inputs|unknown field|not permitted"),
        ("repeat: 0", "greater than or equal to 1"),
        ("min_pass_rate: 1.5", "less than or equal to 1"),
    ],
)
def test_threshold_config_errors(block: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        parse_suite(f"prompts: {{p: hi}}\ntests: [{{}}]\n{block}\n")


def test_run_ok_follows_thresholds_and_baseline() -> None:
    failing = _run([_case(True), _case(False)])
    assert not failing.ok
    assert not failing.gated
    gated = _run(
        [_case(True), _case(False)],
        thresholds=evaluate_thresholds([_case(True), _case(False)], Thresholds(pass_rate=0.5)),
    )
    assert gated.ok
    assert gated.gated
    assert gated.failed_thresholds == []
    data = json.loads(gated.model_dump_json())
    assert data["thresholds"][0]["name"] == "pass_rate"
    assert "baseline" not in data
    assert data["metrics"]["pass_rate"] == 0.5
    assert "thresholds" not in json.loads(failing.model_dump_json())

    before = _run([_case(True), _case(True)])
    gated.baseline = compare_metrics(gated.metrics, before.metrics, max_drop=0.1, source="b.json")
    assert not gated.ok


# --------------------------------------------------------------------------- baseline


def test_compare_metrics() -> None:
    before = compute_metrics(
        [_case(True, tags=["a"], score=4.0), _case(True, tags=["a"], score=4.0)]
    )
    after = compute_metrics(
        [_case(True, tags=["a"], score=3.8), _case(False, tags=["a"], score=3.0)]
    )
    comparison = compare_metrics(after, before, max_drop=0.1, source="old.json")
    deltas = {(d.metric, d.group): d for d in comparison.deltas}
    assert deltas[("pass_rate", "overall")].delta == -0.5
    assert deltas[("pass_rate", "overall")].regressed
    assert deltas[("pass_rate", "p × m")].regressed
    assert deltas[("per_tag.a", "overall")].regressed
    score = deltas[("assertions.llm_judge.mean_score", "overall")]
    assert (score.delta, score.allowed_drop, score.regressed) == (-0.6, 0.5, True)
    assert not comparison.ok
    assert len(comparison.regressions) == 5

    lenient = compare_metrics(after, before, max_drop=0.5, source="old.json")
    assert lenient.ok
    same = compare_metrics(before, before, max_drop=0.0, source="old.json")
    assert same.ok
    assert all(d.delta == 0 for d in same.deltas)


def test_load_report(tmp_path: Path) -> None:
    run = _run([_case(True, tags=["a"])])
    good = tmp_path / "run.json"
    good.write_text(json.dumps({"kind": "promptcheck.run", **json.loads(run.model_dump_json())}))
    assert load_report(good).metrics.per_tag["a"].passed == 1

    v01 = tmp_path / "v01.json"  # v0.1.0 reports have no metrics block
    data = json.loads(run.model_dump_json())
    data.pop("metrics")
    v01.write_text(json.dumps(data))
    assert load_report(v01).metrics.pass_rate == 1.0

    for name, text, error in (
        ("missing.json", None, "cannot read baseline"),
        ("bad.json", "{", "is not valid JSON"),
        ("diff.json", '{"kind": "promptcheck.diff"}', "is not a promptcheck run report"),
        ("list.json", "[]", "is not a promptcheck run report"),
        ("empty.json", "{}", "is not a promptcheck run report"),
    ):
        path = tmp_path / name
        if text is not None:
            path.write_text(text)
        with pytest.raises(PromptcheckError, match=error):
            load_report(path)


# --------------------------------------------------------------------------- repeat


REPEAT_SUITE = """
prompts: {p: "classify {{ x }}"}
providers: [{id: o, model: m, base_url: "http://fake/v1"}]
repeat: 3
min_pass_rate: 0.6
tests:
  - description: flaky
    vars: {x: a}
    assert: [{type: equals, value: ok}]
  - description: strict
    vars: {x: b}
    repeat: 2
    min_pass_rate: 1.0
    assert: [{type: equals, value: ok}]
"""


def _flaky_server(outputs: list[str]) -> FakeServer:
    replies = cycle(outputs)

    def reply(body: dict[str, Any]) -> httpx.Response:
        response = chat_response(next(replies))
        data = json.loads(response.content)
        data["usage"] = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        return httpx.Response(200, json=data)

    return FakeServer(reply=reply)


def test_repeat_records_attempts_and_pass_rate(
    write_suite: Callable[..., Path], tmp_path: Path
) -> None:
    server = _flaky_server(["ok", "no", "ok"])
    path = write_suite(REPEAT_SUITE)
    cache = ResponseCache(tmp_path / "cache")
    run = run_suite(path, cache=cache, transport=server.transport, concurrency=1)
    flaky, strict = run.results
    assert len(flaky.attempts) == 3
    assert flaky.pass_rate == pytest.approx(0.6667, abs=1e-4)
    assert flaky.passed  # 2/3 ≥ 0.6
    assert flaky.output == "no"  # the first failing attempt is shown
    assert flaky.usage == Usage(prompt_tokens=3, completion_tokens=3, total_tokens=6)
    assert len(strict.attempts) == 2
    assert not strict.passed
    assert strict.min_pass_rate == 1.0
    assert len(server.requests) == 5
    run_suite(path, cache=cache, transport=server.transport)
    assert len(server.requests) == 10  # repeats never use the cache
    assert not list((tmp_path / "cache").rglob("*.json"))

    data = json.loads(run.model_dump_json())["results"][0]
    assert data["pass_rate"] == flaky.pass_rate
    assert data["min_pass_rate"] == 0.6
    assert len(data["attempts"]) == 3
    assert set(data["attempts"][0]) >= {"output", "latency_ms", "assertions", "passed"}


def test_repeat_errors(write_suite: Callable[..., Path]) -> None:
    server = FakeServer(reply=lambda body: httpx.Response(400, json={"error": "bad"}))
    run = run_suite(write_suite(REPEAT_SUITE), cache=False, transport=server.transport)
    assert all(r.status == "error" for r in run.results)


def test_suite_thresholds_gate_the_run(write_suite: Callable[..., Path]) -> None:
    suite = REPEAT_SUITE + "thresholds: {pass_rate: 0.5}\n"
    server = _flaky_server(["ok", "no", "ok"])
    run = run_suite(write_suite(suite), cache=False, transport=server.transport, concurrency=1)
    assert run.gated
    assert run.ok
    failing = _flaky_server(["no"])
    run = run_suite(write_suite(suite), cache=False, transport=failing.transport)
    assert not run.ok
    assert run.failed_thresholds[0].actual == 0.0
    lenient = run_suite(
        write_suite(suite), cache=False, transport=failing.transport, min_pass_rate=0.0
    )
    assert lenient.ok
    assert lenient.thresholds is not None
    assert lenient.thresholds[0].required == 0.0


# --------------------------------------------------------------------------- CLI


GATED = """
prompts: {p: "{{ q }}"}
providers:
  - id: m
    type: mock
    responses: [{match: good, output: ok}]
    default_response: bad
tests:
  - {description: one, vars: {q: good}, tags: [core], assert: [{type: equals, value: ok}]}
  - {description: two, vars: {q: good}, tags: [core], assert: [{type: equals, value: ok}]}
  - {description: three, vars: {q: nope}, tags: [edge], assert: [{type: equals, value: ok}]}
"""


def test_cli_thresholds_decide_exit_code(write_suite: Callable[..., Path]) -> None:
    plain = write_suite(GATED)
    assert cli.invoke(app, ["run", str(plain)]).exit_code == 1
    result = cli.invoke(app, ["run", str(plain), "--min-pass-rate", "0.6"])
    assert result.exit_code == 0, result.output
    assert "Thresholds" in result.output
    assert "all 1 threshold(s) met" in result.output
    result = cli.invoke(app, ["run", str(plain), "--min-pass-rate", "0.9"])
    assert result.exit_code == 1
    assert "NOT MET" in result.output
    assert "1 of 1 threshold(s) not met" in result.output

    gated = write_suite(GATED + "thresholds: {per_tag: {core: 1.0}}\n", name="gated.yaml")
    assert cli.invoke(app, ["run", str(gated)]).exit_code == 0
    result = cli.invoke(app, ["run", str(gated), "-f", "json"])
    data = json.loads(result.output)
    assert data["thresholds"][0]["name"] == "per_tag.core"
    assert data["metrics"]["per_tag"]["edge"]["pass_rate"] == 0.0


def test_cli_baseline(write_suite: Callable[..., Path], tmp_path: Path) -> None:
    good = write_suite(GATED.replace("default_response: bad", "default_response: ok"))
    report = tmp_path / "before.json"
    assert cli.invoke(app, ["run", str(good), "-f", "json", "-o", str(report)]).exit_code == 0

    worse = write_suite(GATED, name="worse.yaml")
    args = ["run", str(worse), "--min-pass-rate", "0.5", "--baseline", str(report)]
    result = cli.invoke(app, args)
    assert result.exit_code == 1
    assert "REGRESSION" in result.output
    assert "regression(s) against the baseline" in result.output
    assert cli.invoke(app, [*args, "--max-drop", "1"]).exit_code == 0  # edge tag: 1.0 → 0.0

    result = cli.invoke(app, [*args, "-f", "json"])
    data = json.loads(result.output)
    assert data["baseline"]["baseline"] == str(report)
    assert any(d["regressed"] for d in data["baseline"]["deltas"])

    result = cli.invoke(app, ["run", str(good), "--baseline", str(tmp_path / "none.json")])
    assert result.exit_code == 2
    assert "cannot read baseline" in result.output
