"""Image inputs: validation, data URLs, attachment to messages, the cache key and the runner."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from promptcheck.cache import ResponseCache
from promptcheck.config import parse_suite
from promptcheck.errors import ConfigError
from promptcheck.images import attach_images, image_url, is_url, resolve_image
from promptcheck.runner import run_suite
from tests.helpers import FakeServer, chat_response

PNG = b"\x89PNG\r\n\x1a\nfake"


@pytest.fixture
def images(tmp_path: Path) -> Path:
    (tmp_path / "receipt.png").write_bytes(PNG)
    (tmp_path / "photo.JPG").write_bytes(b"jpeg")
    (tmp_path / "scan.pdf").write_bytes(b"%PDF")
    return tmp_path


def test_is_url() -> None:
    assert is_url("https://x/y.png")
    assert is_url("data:image/png;base64,AA")
    assert not is_url("receipt.png")


def test_resolve_image(images: Path) -> None:
    assert resolve_image("receipt.png", images) == str(images / "receipt.png")
    assert resolve_image("photo.JPG", images) == str(images / "photo.JPG")
    assert resolve_image("https://x/a.webp?v=1", images) == "https://x/a.webp?v=1"


@pytest.mark.parametrize(
    ("ref", "error"),
    [
        ("scan.pdf", "PDF files are not supported as images; export the pages to PNG first"),
        ("https://x/doc.PDF?dl=1", "PDF files are not supported"),
        ("notes.txt", r"unsupported image type \.txt; use gif, jpeg, jpg, png, webp"),
        ("noext", r"unsupported image type \(none\)"),
        ("missing.png", "image file not found: missing.png"),
        ("  ", "non-empty paths or URLs"),
    ],
)
def test_resolve_image_errors(images: Path, ref: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        resolve_image(ref, images)


def test_image_url(images: Path) -> None:
    encoded = base64.b64encode(PNG).decode()
    assert image_url(str(images / "receipt.png")) == f"data:image/png;base64,{encoded}"
    assert image_url(str(images / "photo.JPG")).startswith("data:image/jpeg;base64,")
    assert image_url("https://x/a.png") == "https://x/a.png"


def test_attach_images_to_last_user_message(images: Path) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "read this"},
    ]
    assert attach_images(messages, []) is messages
    result = attach_images(messages, [str(images / "receipt.png"), "https://x/b.png"])
    assert messages[-1]["content"] == "read this"  # input untouched
    assert result[1]["content"] == "first"
    parts = result[-1]["content"]
    assert parts[0] == {"type": "text", "text": "read this"}
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[2] == {"type": "image_url", "image_url": {"url": "https://x/b.png"}}
    again = attach_images(result, ["https://x/c.png"])
    assert len(again[-1]["content"]) == 4


def test_attach_images_needs_a_user_message() -> None:
    with pytest.raises(ValueError, match="need a user message"):
        attach_images([{"role": "system", "content": "s"}], ["https://x/a.png"])


def test_config_resolves_images(images: Path) -> None:
    suite = parse_suite(
        "prompts: {p: {template: hi}}\n"
        "defaults: {images: [receipt.png]}\n"
        "tests:\n"
        "  - images: [https://x/a.png]\n"
        "  - {}\n",
        base_dir=images,
    )
    assert suite.case_images(suite.tests[0]) == [str(images / "receipt.png"), "https://x/a.png"]
    assert suite.case_images(suite.tests[1]) == [str(images / "receipt.png")]


@pytest.mark.parametrize(
    ("block", "error"),
    [
        ("tests: [{images: [scan.pdf]}]", r"images\[0\]: 'scan\.pdf': PDF files are not supported"),
        ("defaults: {images: [nope.png]}\ntests: [{}]", "image file not found: nope.png"),
    ],
)
def test_config_image_errors(images: Path, block: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        parse_suite(f"prompts: {{p: {{template: hi}}}}\n{block}\n", base_dir=images)


def test_mock_provider_ignores_images(write_suite: Callable[..., Path], images: Path) -> None:
    path = write_suite(
        "prompts: {p: {template: 'total of {{ name }}'}}\n"
        "providers: [{id: m, type: mock}]\n"
        "tests:\n"
        "  - vars: {name: receipt}\n"
        "    images: [receipt.png]\n"
        "    assert: [{type: equals, value: total of receipt}]\n"
    )
    result = run_suite(path, cache=False)
    assert result.results[0].passed
    assert result.results[0].rendered_prompt == "total of receipt"


def test_images_sent_and_hashed_into_the_cache_key(
    write_suite: Callable[..., Path], tmp_path: Path
) -> None:
    server = FakeServer(reply=lambda body: chat_response("ok"))
    image = tmp_path / "receipt.png"
    image.write_bytes(PNG)
    path = write_suite(
        "prompts: {p: {template: read}}\n"
        "providers: [{id: o, model: m, base_url: 'http://fake/v1'}]\n"
        "tests: [{images: [receipt.png]}]\n"
    )
    cache = ResponseCache(tmp_path / "cache")
    run_suite(path, cache=cache, transport=server.transport)
    content = server.bodies[0]["messages"][-1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")

    run_suite(path, cache=cache, transport=server.transport)
    assert len(server.requests) == 1  # same image bytes → cache hit

    image.write_bytes(PNG + b"changed")
    run_suite(path, cache=cache, transport=server.transport)
    assert len(server.requests) == 2  # new bytes → new key
    stored = [json.loads(p.read_text()) for p in (tmp_path / "cache").rglob("*.json")]
    assert all("base64" not in json.dumps(entry) for entry in stored)


def test_unreadable_image_becomes_a_case_error(
    write_suite: Callable[..., Path], tmp_path: Path
) -> None:
    image = tmp_path / "receipt.png"
    image.write_bytes(PNG)
    path = write_suite(
        "prompts: {p: {template: read}}\n"
        "providers: [{id: m, type: mock}]\n"
        "tests: [{images: [receipt.png]}]\n"
    )
    from promptcheck.config import load_suite

    suite = load_suite(path)
    image.unlink()
    result = run_suite(
        suite, cache=False, transport=httpx.MockTransport(lambda r: chat_response(""))
    )
    assert result.results[0].status == "error"
    assert "receipt.png" in (result.results[0].error or "")
