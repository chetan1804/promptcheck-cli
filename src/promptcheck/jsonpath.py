"""A small JSONPath subset, implemented without dependencies.

Supported: ``$`` (root), ``.key``, ``['key']`` / ``["key"]``, ``[n]`` (negative counts from the
end), ``[*]`` and ``.*`` (every element / value). The leading ``$`` is optional, so ``route`` and
``$.route`` are the same path.
"""

from __future__ import annotations

import re
from typing import Any, Final

WILDCARD: Final = object()
Step = str | int | object

_TOKEN_RE = re.compile(
    r"""
    \.(?P<dot>[^.\[\]]+)            # .key or .*
    | \[(?P<index>-?\d+)\]          # [3] / [-1]
    | \[\*\]                        # [*]
    | \[(?P<quote>['"])(?P<qkey>.*?)(?P=quote)\]   # ['key'] / ["key"]
    """,
    re.VERBOSE,
)


def parse_path(path: str) -> list[Step]:
    """Parse ``path`` into steps.

    Raises:
        ValueError: if the path is empty or has syntax this subset does not support.
    """
    text = path.strip()
    if not text:
        raise ValueError("JSONPath must not be empty")
    if text.startswith("$"):
        text = text[1:]
    elif not text.startswith((".", "[")):
        text = "." + text
    steps: list[Step] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise ValueError(f"unsupported JSONPath syntax at {text[position:]!r} in {path!r}")
        if match.group("dot") is not None:
            key = match.group("dot")
            steps.append(WILDCARD if key == "*" else key)
        elif match.group("index") is not None:
            steps.append(int(match.group("index")))
        elif match.group("qkey") is not None:
            steps.append(match.group("qkey"))
        else:
            steps.append(WILDCARD)
        position = match.end()
    return steps


def find(document: Any, path: str | list[Step]) -> list[Any]:
    """Every value in ``document`` that ``path`` selects (empty when nothing matches)."""
    steps = parse_path(path) if isinstance(path, str) else path
    current: list[Any] = [document]
    for step in steps:
        selected: list[Any] = []
        for node in current:
            if step is WILDCARD:
                if isinstance(node, list):
                    selected.extend(node)
                elif isinstance(node, dict):
                    selected.extend(node.values())
            elif isinstance(step, int):
                if isinstance(node, list) and -len(node) <= step < len(node):
                    selected.append(node[step])
            elif isinstance(node, dict) and step in node:
                selected.append(node[step])
        current = selected
    return current
