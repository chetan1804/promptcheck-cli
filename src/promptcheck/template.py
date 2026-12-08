"""Prompt template rendering.

Templates use ``{{var}}`` placeholders. Rendering is powered by Jinja2 with ``StrictUndefined`` so a
missing variable is an error rather than silently becoming an empty string.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jinja2

from promptcheck.errors import TemplateRenderError

_ENV = jinja2.Environment(
    undefined=jinja2.StrictUndefined,
    autoescape=False,
    keep_trailing_newline=True,
)


def check_template(source: str) -> None:
    """Raise ``ValueError`` if ``source`` is not a syntactically valid template."""
    try:
        _ENV.parse(source)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(f"template syntax error on line {exc.lineno}: {exc.message}") from exc


def render(source: str, variables: Mapping[str, Any]) -> str:
    """Render ``source`` with ``variables``.

    Raises:
        TemplateRenderError: if the template references an undefined variable or fails to render.
    """
    try:
        return _ENV.from_string(source).render(**variables)
    except jinja2.UndefinedError as exc:
        raise TemplateRenderError(f"template variable error: {exc.message}") from exc
    except Exception as exc:
        raise TemplateRenderError(f"template error: {type(exc).__name__}: {exc}") from exc
