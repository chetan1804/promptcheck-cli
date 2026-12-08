"""On-disk response cache keyed by a sha256 of the normalised request."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(".promptcheck") / "cache"
CACHE_VERSION = 1


def cache_key(identity: dict[str, Any], messages: list[dict[str, str]], **params: Any) -> str:
    """sha256 of the provider identity, messages and sampling params, as canonical JSON."""
    normalized = {
        "v": CACHE_VERSION,
        "provider": identity,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "params": {k: v for k, v in sorted(params.items()) if v is not None},
    }
    blob = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Stores one JSON file per key under ``directory/<key[:2]>/<key>.json``."""

    def __init__(self, directory: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.directory = Path(directory)
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the stored entry, or ``None`` when absent or unreadable."""
        try:
            data = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.misses += 1
            return None
        if not isinstance(data, dict) or "text" not in data:
            self.misses += 1
            return None
        self.hits += 1
        return data

    def set(self, key: str, entry: dict[str, Any]) -> None:
        """Write ``entry`` atomically (temp file + rename) so readers never see half a file."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(entry, handle, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def clear(self) -> int:
        """Delete every cached entry; return how many were removed."""
        removed = 0
        if self.directory.exists():
            for file in self.directory.rglob("*.json"):
                file.unlink()
                removed += 1
        return removed
