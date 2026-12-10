"""llm-replay integration: settings precedence, record → replay, misses, cache, CLI and pytest.

Cassettes are recorded through an injected fake transport, so nothing reaches the network.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from promptcheck.cli import app
from promptcheck.config import load_suite, parse_suite
from promptcheck.errors import PromptcheckError, ProviderError
from promptcheck.providers.litellm_provider import map_error
from promptcheck.replay import (
    ReplayMissError,
    ReplaySettings,
    default_cassette_name,
    import_llm_replay,
    resolve_replay,
)
from promptcheck.runner import run_suite
from tests.helpers import FakeServer, chat_response

cli = CliRunner()

SUITE = """
prompts: {p: "Route: {{ q }}"}
providers: [{id: o, model: m, base_url: "http://fake/v1"}]
tests:
  - {description: rent, vars: {q: pay rent}, assert: [{type: contains, value: budget}]}
  - {description: hi, vars: {q: hello}, assert: [{type: contains, value: chat}]}
"""


def _reply(body: dict[str, Any]) -> httpx.Response:
    question = body["messages"][-1]["content"]
    return chat_response('{"route": "budget"}' if "rent" in question else '{"route": "chat"}')


def _refuse(body: dict[str, Any]) -> httpx.Response:
    raise AssertionError("the model must not be called while replaying")


# --------------------------------------------------------------------------- settings


def test_default_cassette_name() -> None:
    assert default_cassette_name(Path("a/router.promptcheck.yaml")) == "router.yaml"
    assert default_cassette_name(Path("router.yml")) == "router.yaml"
    assert default_cassette_name(None) == "promptcheck.yaml"


def test_resolve_replay_precedence(tmp_path: Path) -> None:
    path = tmp_path / "router.promptcheck.yaml"
    path.write_text(SUITE)
    plain = load_suite(path)
    assert resolve_replay(plain, environ={}) is None
    from_env = resolve_replay(plain, environ={"LLM_REPLAY_MODE": " Replay "})
    assert from_env == ReplaySettings("replay", tmp_path / "cassettes" / "router.yaml")
    env_dir = resolve_replay(
        plain, environ={"LLM_REPLAY_MODE": "auto", "LLM_REPLAY_DIR": str(tmp_path / "e")}
    )
    assert env_dir == ReplaySettings("auto", tmp_path / "e" / "router.yaml")

    path.write_text(SUITE + "replay: {cassette: tapes/r.yaml, mode: record}\n")
    configured = load_suite(path)
    assert resolve_replay(configured, environ={}) == ReplaySettings(
        "record", tmp_path / "tapes" / "r.yaml"
    )
    assert resolve_replay(configured, environ={"LLM_REPLAY_MODE": "replay"}) == ReplaySettings(
        "replay", tmp_path / "tapes" / "r.yaml"
    )
    cli_wins = resolve_replay(
        configured,
        mode="auto",
        cassette_dir=tmp_path / "c",
        environ={"LLM_REPLAY_MODE": "replay", "LLM_REPLAY_DIR": "/nope"},
    )
    assert cli_wins == ReplaySettings("auto", tmp_path / "c" / "r.yaml")
    assert resolve_replay(configured, mode="off", environ={}) is None
    assert resolve_replay(configured, environ={"LLM_REPLAY_MODE": "off"}) is None
    with pytest.raises(PromptcheckError, match="invalid replay mode 'later'"):
        resolve_replay(configured, mode="later", environ={})


def test_replay_block_defaults_to_auto_and_in_memory_suites() -> None:
    suite = parse_suite(SUITE + "replay: {}\n")
    assert resolve_replay(suite, environ={}) == ReplaySettings(
        "auto", Path("cassettes") / "promptcheck.yaml"
    )


def test_missing_llm_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "llm_replay", None)
    with pytest.raises(PromptcheckError, match=r"promptcheck-cli\[replay\]"):
        import_llm_replay()


def test_replay_config_errors() -> None:
    with pytest.raises(PromptcheckError, match=r"replay\.mode"):
        parse_suite(SUITE + "replay: {mode: sometimes}\n")


# --------------------------------------------------------------------------- record / replay


@pytest.fixture
def recorded(write_suite: Callable[..., Path]) -> Path:
    """A suite with a cassette recorded from the fake server."""
    path = write_suite(SUITE, name="router.promptcheck.yaml")
    cassette = path.parent / "cassettes" / "router.yaml"
    server = FakeServer(reply=_reply)
    run = run_suite(
        path, transport=server.transport, replay=ReplaySettings("record", cassette), cache=False
    )
    assert run.ok
    assert len(server.requests) == 2
    assert cassette.is_file()
    return path


def test_replay_answers_from_the_cassette(recorded: Path) -> None:
    server = FakeServer(reply=_refuse)
    cassette = recorded.parent / "cassettes" / "router.yaml"
    run = run_suite(recorded, transport=server.transport, replay=ReplaySettings("replay", cassette))
    assert run.ok
    assert [r.output for r in run.results] == ['{"route": "budget"}', '{"route": "chat"}']
    assert server.requests == []


def test_replay_miss_is_a_config_error(recorded: Path) -> None:
    changed = recorded.read_text().replace("Route:", "Classify:")
    recorded.write_text(changed)
    cassette = recorded.parent / "cassettes" / "router.yaml"
    with pytest.raises(ReplayMissError, match=r"replay miss in cassette .*router\.yaml"):
        run_suite(
            recorded,
            transport=FakeServer(reply=_refuse).transport,
            replay=ReplaySettings("replay", cassette),
        )


def test_auto_replay_from_suite_config_disables_the_cache(
    recorded: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(recorded.parent)
    recorded.write_text(recorded.read_text() + "replay: {mode: replay}\n")
    run = run_suite(recorded, transport=FakeServer(reply=_refuse).transport)
    assert run.ok
    assert not (recorded.parent / ".promptcheck").exists()

    run = run_suite(
        recorded,
        transport=FakeServer(reply=_refuse).transport,
        cache=True,
        cache_dir=recorded.parent / "c",
    )
    assert run.ok
    assert len(list((recorded.parent / "c").rglob("*.json"))) == 2


def test_litellm_cassette_miss_is_not_retryable() -> None:
    llm_replay = import_llm_replay()
    try:
        try:
            raise llm_replay.CassetteMissError("no match")
        except Exception as inner:
            raise RuntimeError("APIConnectionError wrapper") from inner
    except RuntimeError as outer:
        error = map_error(outer, "l")
    assert isinstance(error, ProviderError)
    assert not error.retryable


# --------------------------------------------------------------------------- CLI and pytest


def test_cli_replay_mode(recorded: Path) -> None:
    result = cli.invoke(app, ["run", str(recorded), "--replay-mode", "replay", "-f", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["summary"]["passed"] == 2

    moved = recorded.parent / "elsewhere"
    (recorded.parent / "cassettes").rename(moved)
    args = ["run", str(recorded), "--replay-mode", "replay"]
    assert cli.invoke(app, [*args, "--cassette-dir", str(moved)]).exit_code == 0
    result = cli.invoke(app, args)
    assert result.exit_code == 2
    assert "replay miss" in result.output
    assert "--replay-mode record" in result.output


def test_cli_replay_mode_off_ignores_suite_config(write_suite: Callable[..., Path]) -> None:
    path = write_suite(
        "prompts: {p: hi}\nproviders: [{id: m, type: mock}]\ntests: [{}]\nreplay: {mode: replay}\n"
    )
    assert cli.invoke(app, ["run", str(path), "--replay-mode", "off"]).exit_code == 0


def test_pytest_replay_options(pytester: pytest.Pytester, recorded: Path) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    (pytester.path / recorded.name).write_text(recorded.read_text())
    (pytester.path / "cassettes").mkdir()
    cassette = recorded.parent / "cassettes" / "router.yaml"
    (pytester.path / "cassettes" / "router.yaml").write_text(cassette.read_text())

    result = pytester.runpytest("--promptcheck-replay-mode", "replay", "-q")
    result.assert_outcomes(passed=2)
    result = pytester.runpytest("--llm-replay-mode", "replay", "-q")
    result.assert_outcomes(passed=2)
    result = pytester.runpytest(
        "--llm-replay-mode", "replay", "--llm-replay-dir", "elsewhere", "-q"
    )
    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(["*promptcheck could not run router.promptcheck.yaml*replay miss*"])


def test_cli_errors_are_not_hard_wrapped(recorded: Path) -> None:
    """Long paths (e.g. Windows temp dirs) must not split the message or the suggested command."""
    deep = recorded.parent / ("very-long-directory-name-" * 4) / "cassettes"
    args = ["run", str(recorded), "--replay-mode", "replay", "--cassette-dir", str(deep)]
    result = cli.invoke(app, args)
    assert result.exit_code == 2
    first_line = result.output.strip().splitlines()[0]
    assert str(deep) in first_line
    assert "--replay-mode record" in result.output
