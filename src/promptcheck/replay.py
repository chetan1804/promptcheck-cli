"""Deterministic runs with llm-replay cassettes (``pip install "promptcheck-cli[replay]"``).

While a replay block is active, every httpx request made by any provider (``openai_compat``,
``litellm`` and plugin providers that use httpx) is recorded to or replayed from a cassette.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, TracebackType
from typing import TYPE_CHECKING, Any

from promptcheck.errors import PromptcheckError

if TYPE_CHECKING:
    from promptcheck.config import Suite

MODES = ("auto", "record", "replay", "off")
ENV_MODE = "LLM_REPLAY_MODE"
ENV_DIR = "LLM_REPLAY_DIR"
INSTALL_HINT = 'replay needs llm-replay: pip install "promptcheck-cli[replay]"'


class ReplayMissError(PromptcheckError):
    """A request had no recorded match while replaying: a configuration problem, not a failure."""


@dataclass(frozen=True)
class ReplaySettings:
    """The resolved replay mode and cassette file for one suite."""

    mode: str
    cassette: Path


def default_cassette_name(suite_path: Path | None) -> str:
    """``<suite stem>.yaml``, with a trailing ``.promptcheck`` removed from the stem."""
    if suite_path is None:
        return "promptcheck.yaml"
    stem = suite_path.name
    for suffix in (".yaml", ".yml"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    if stem.endswith(".promptcheck"):
        stem = stem[: -len(".promptcheck")]
    return f"{stem}.yaml"


def resolve_replay(
    suite: Suite,
    *,
    mode: str | None = None,
    cassette_dir: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ReplaySettings | None:
    """Combine CLI options, environment and suite config (in that order of precedence).

    Returns ``None`` when replay is not requested anywhere, or the resolved mode is ``off``.
    """
    env = os.environ if environ is None else environ
    config = suite.replay
    resolved = mode or env.get(ENV_MODE, "").strip() or (config.mode if config else None)
    if not resolved:
        return None
    resolved = resolved.strip().lower()
    if resolved not in MODES:
        raise PromptcheckError(
            f"invalid replay mode {resolved!r}; choose one of: {', '.join(MODES)}"
        )
    if resolved == "off":
        return None

    suite_dir = suite.path.parent if suite.path is not None else Path(".")
    configured = Path(config.cassette) if config and config.cassette else None
    name = configured.name if configured else default_cassette_name(suite.path)
    directory_override = cassette_dir or env.get(ENV_DIR, "").strip() or None
    if directory_override:
        directory = Path(directory_override)
    elif configured is not None:
        directory = suite_dir / configured.parent
    else:
        directory = suite_dir / "cassettes"
    return ReplaySettings(mode=resolved, cassette=directory / name)


def import_llm_replay() -> ModuleType:
    try:
        return importlib.import_module("llm_replay")
    except ImportError as exc:
        raise PromptcheckError(INSTALL_HINT) from exc


class ReplayBlock:
    """Async context manager wrapping ``llm_replay.replay`` around a run.

    A cassette miss, whether raised directly or swallowed by an SDK and only recorded on the
    cassette, becomes a :class:`ReplayMissError` carrying llm-replay's diff message.
    """

    def __init__(self, settings: ReplaySettings) -> None:
        self.settings = settings
        self._module = import_llm_replay()
        self._block: Any = None
        self.cassette: Any = None

    async def __aenter__(self) -> ReplayBlock:
        self._block = self._module.replay(self.settings.cassette, mode=self.settings.mode)
        self.cassette = await self._block.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        miss_type = self._module.CassetteMissError
        try:
            await self._block.__aexit__(exc_type, exc, tb)
        except miss_type as miss:
            raise self._error(miss) from miss
        if isinstance(exc, miss_type):
            raise self._error(exc) from exc
        misses = list(getattr(self.cassette, "misses", []) or [])
        if misses and self.settings.mode == "replay":
            raise self._error(misses[0]) from (exc if isinstance(exc, BaseException) else None)

    def _error(self, miss: BaseException) -> ReplayMissError:
        return ReplayMissError(
            f"replay miss in cassette {self.settings.cassette} (mode {self.settings.mode}); "
            f"record it with --replay-mode record or auto.\n{miss}"
        )
