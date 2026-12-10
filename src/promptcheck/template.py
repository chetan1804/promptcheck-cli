"""Prompt template rendering.

Templates use ``{{var}}`` placeholders. Rendering is powered by Jinja2 with ``StrictUndefined`` so a
missing variable is an error rather than silently becoming an empty string.

Templates loaded from files can ``{% include %}`` and ``{% import %}`` other files found on a search
path (the template's own directory plus the suite's ``template_dirs``). A leading YAML front matter
block (``---`` … ``---``) is stripped from every template file, including partials.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import jinja2
import yaml

from promptcheck.errors import TemplateRenderError

_FRONT_MATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(?:(?P<body>.*?)\r?\n)?---[ \t]*(?:\r?\n|\Z)", re.DOTALL
)
_WHOLE_EXPRESSION_RE = re.compile(r"\A\s*\{\{(?P<expr>(?:(?!\}\}|\{\{).)+)\}\}\s*\Z", re.DOTALL)


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a leading ``---`` YAML front matter block from ``text``.

    Returns ``(metadata, body)``; ``metadata`` is empty when there is no front matter.

    Raises:
        ValueError: if the front matter is not valid YAML or not a mapping.
    """
    match = _FRONT_MATTER_RE.match(text)
    if match is None:
        return {}, text
    try:
        data = yaml.safe_load(match.group("body") or "")
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML front matter: {exc}") from None
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("YAML front matter must be a mapping (key: value pairs)")
    return data, text[match.end() :]


class FrontMatterLoader(jinja2.FileSystemLoader):
    """A ``FileSystemLoader`` that strips YAML front matter from included templates."""

    def get_source(
        self, environment: jinja2.Environment, template: str
    ) -> tuple[str, str, Callable[[], bool]]:
        source, filename, uptodate = super().get_source(environment, template)
        try:
            _, body = split_front_matter(source)
        except ValueError:
            body = source
        return body, filename, uptodate


@functools.lru_cache(maxsize=128)
def _environment(search_path: tuple[str, ...]) -> jinja2.Environment:
    return jinja2.Environment(
        loader=FrontMatterLoader(list(search_path)) if search_path else None,
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )


def environment(search_path: Sequence[str | Path] = ()) -> jinja2.Environment:
    """The (cached) Jinja2 environment for a template search path."""
    return _environment(tuple(str(p) for p in search_path))


def check_template(source: str, search_path: Sequence[str | Path] = ()) -> None:
    """Raise ``ValueError`` if ``source`` is not a syntactically valid template."""
    try:
        environment(search_path).parse(source)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(f"template syntax error on line {exc.lineno}: {exc.message}") from exc


def render(
    source: str, variables: Mapping[str, Any], search_path: Sequence[str | Path] = ()
) -> str:
    """Render ``source`` with ``variables``; includes resolve against ``search_path``.

    Raises:
        TemplateRenderError: if the template references an undefined variable, includes a missing
            file, or otherwise fails to render.
    """
    try:
        return environment(search_path).from_string(source).render(**variables)
    except jinja2.UndefinedError as exc:
        raise TemplateRenderError(f"template variable error: {exc.message}") from exc
    except jinja2.TemplateNotFound as exc:
        searched = ", ".join(str(p) for p in search_path) or "no template directories"
        raise TemplateRenderError(
            f"template not found: {exc.name!r} (searched: {searched})"
        ) from exc
    except Exception as exc:
        raise TemplateRenderError(f"template error: {type(exc).__name__}: {exc}") from exc


def is_templated(value: Any) -> bool:
    """True if ``value`` (or any string nested in it) contains ``{{`` or ``{%``."""
    if isinstance(value, str):
        return "{{" in value or "{%" in value
    if isinstance(value, Mapping):
        return any(is_templated(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(is_templated(v) for v in value)
    return False


def render_value(value: Any, variables: Mapping[str, Any], *, native: bool = True) -> Any:
    """Render template strings nested anywhere in ``value``.

    Only strings containing ``{{`` or ``{%`` are rendered. With ``native`` (the default) a string
    that is a single expression, such as ``"{{ expected }}"``, evaluates to the expression's
    native value (a number stays a number); other template strings render to text.

    Raises:
        TemplateRenderError: on undefined variables or invalid templates.
    """
    if isinstance(value, str):
        if not is_templated(value):
            return value
        match = _WHOLE_EXPRESSION_RE.match(value) if native else None
        if match is not None:
            return _evaluate(match.group("expr").strip(), variables)
        return render(value, variables)
    if isinstance(value, Mapping):
        return {k: render_value(v, variables, native=native) for k, v in value.items()}
    if isinstance(value, list):
        return [render_value(v, variables, native=native) for v in value]
    return value


def _evaluate(expression: str, variables: Mapping[str, Any]) -> Any:
    try:
        compiled = environment().compile_expression(expression, undefined_to_none=False)
        result = compiled(**variables)
        if isinstance(result, jinja2.Undefined):
            str(result)  # StrictUndefined raises UndefinedError here
    except jinja2.UndefinedError as exc:
        raise TemplateRenderError(f"template variable error: {exc.message}") from exc
    except Exception as exc:
        raise TemplateRenderError(f"template error: {type(exc).__name__}: {exc}") from exc
    return result
