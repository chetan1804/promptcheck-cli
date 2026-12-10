"""Shared fixtures. Every test runs with real network access disabled."""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

pytest_plugins = ["pytester"]

FIXTURES = Path(__file__).parent / "fixtures"


class NetworkBlockedError(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any real HTTP request fail loudly; tests must use mock transports."""

    async def _async_block(self: object, request: httpx.Request) -> httpx.Response:
        raise NetworkBlockedError(f"real network call attempted: {request.url}")

    def _sync_block(self: object, request: httpx.Request) -> httpx.Response:
        raise NetworkBlockedError(f"real network call attempted: {request.url}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _async_block)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _sync_block)
    # Replay settings from the developer's shell must not change what the tests do.
    for name in ("LLM_REPLAY_MODE", "LLM_REPLAY_DIR"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def write_suite(tmp_path: Path) -> Callable[..., Path]:
    """Write dedented YAML to a file in a temp dir and return its path."""

    def _write(text: str, name: str = "suite.yaml") -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return _write


MOCK_SUITE = """\
description: mock suite
prompts:
  greet: "Say hello to {{name}}"
  shout:
    template: "SHOUT HELLO TO {{name}}"
    system: "You are loud."
providers:
  - id: mock
    type: mock
    responses:
      - match: "shout"
        output: "HELLO FRIEND!"
      - match: "alice"
        output: "Hello Alice, nice to meet you."
    default_response: "Hi there."
defaults:
  assert:
    - type: max_length
      value: 100
tests:
  - description: greets alice
    vars: {name: Alice}
    assert:
      - type: icontains
        value: alice
  - description: greets bob
    vars: {name: Bob}
    assert:
      - type: contains
        value: Bob
"""


@pytest.fixture
def mock_suite_path(write_suite: Callable[..., Path]) -> Path:
    return write_suite(MOCK_SUITE)
