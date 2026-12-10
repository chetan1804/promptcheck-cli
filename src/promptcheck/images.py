"""Image inputs for multimodal prompts (``images:`` on tests and defaults)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from promptcheck.types import Message

IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_URL_PREFIXES = ("http://", "https://", "data:")


def is_url(ref: str) -> bool:
    return ref.startswith(_URL_PREFIXES)


def resolve_image(ref: str, base_dir: Path) -> str:
    """Validate an image reference: URLs pass through, paths resolve against ``base_dir``.

    Raises:
        ValueError: for PDFs, unsupported extensions and missing files.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("image entries must be non-empty paths or URLs")
    lowered = ref.lower().split("?", 1)[0]
    if lowered.endswith(".pdf"):
        raise ValueError(
            f"{ref!r}: PDF files are not supported as images; export the pages to PNG first"
        )
    if is_url(ref):
        return ref
    suffix = Path(lowered).suffix
    if suffix not in IMAGE_MIME_TYPES:
        allowed = ", ".join(sorted({s.lstrip(".") for s in IMAGE_MIME_TYPES}))
        raise ValueError(f"{ref!r}: unsupported image type {suffix or '(none)'}; use {allowed}")
    path = (base_dir / ref).resolve()
    if not path.is_file():
        raise ValueError(f"image file not found: {ref}")
    return str(path)


def image_url(ref: str) -> str:
    """A URL for ``ref``: remote URLs unchanged, local files as base64 ``data:`` URLs."""
    if is_url(ref):
        return ref
    path = Path(ref)
    mime = IMAGE_MIME_TYPES[path.suffix.lower()]
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def attach_images(messages: list[Message], images: list[str]) -> list[Message]:
    """Return ``messages`` with ``images`` appended to the last user message as content parts."""
    if not images:
        return messages
    result = [dict(m) for m in messages]
    for message in reversed(result):
        if message.get("role") == "user":
            content = message.get("content")
            parts: list[Any] = (
                list(content)
                if isinstance(content, list)
                else [{"type": "text", "text": content or ""}]
            )
            parts.extend({"type": "image_url", "image_url": {"url": image_url(i)}} for i in images)
            message["content"] = parts
            return result
    raise ValueError("images need a user message to attach to")
