"""Stable JSON report (see docs/json-schema.md)."""

from __future__ import annotations

import json
from typing import Any

from promptcheck._version import __version__
from promptcheck.diff import DiffResult
from promptcheck.results import RunResult

SCHEMA_VERSION = 1


def run_to_dict(run: RunResult) -> dict[str, Any]:
    """The documented ``promptcheck.run`` JSON document."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "promptcheck.run",
        "promptcheck_version": __version__,
        **run.model_dump(mode="json"),
    }


def diff_to_dict(diff: DiffResult) -> dict[str, Any]:
    """The documented ``promptcheck.diff`` JSON document."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "promptcheck.diff",
        "promptcheck_version": __version__,
        **diff.model_dump(mode="json"),
    }


def render_json(report: RunResult | DiffResult) -> str:
    data = run_to_dict(report) if isinstance(report, RunResult) else diff_to_dict(report)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
