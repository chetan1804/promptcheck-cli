from __future__ import annotations

import pytest

from promptcheck.errors import TemplateRenderError
from promptcheck.template import check_template, render


def test_render_substitutes_variables() -> None:
    rendered = render("Hi {{name}}, you are {{ age }}", {"name": "Ann", "age": 3})
    assert rendered == "Hi Ann, you are 3"


def test_render_supports_jinja_filters() -> None:
    assert render("{{ items | join(', ') }}", {"items": ["a", "b"]}) == "a, b"


def test_render_missing_variable_raises() -> None:
    with pytest.raises(TemplateRenderError, match="'name' is undefined"):
        render("Hi {{name}}", {})


def test_render_runtime_error_is_wrapped() -> None:
    with pytest.raises(TemplateRenderError, match="template error"):
        render("{{ 1 / 0 }}", {})


def test_check_template_rejects_bad_syntax() -> None:
    with pytest.raises(ValueError, match="syntax error on line 1"):
        check_template("Hello {{ name")


def test_check_template_accepts_valid() -> None:
    check_template("Hello {{ name }}")
