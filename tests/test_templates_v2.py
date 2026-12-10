"""v0.2.0: template files with includes, front matter, system_file, messages, metadata."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from promptcheck import load_suite, run_suite
from promptcheck.config import parse_suite
from promptcheck.errors import ConfigError, TemplateRenderError
from promptcheck.report import render_html, render_json
from promptcheck.runner import build_messages, prompt_text
from promptcheck.template import is_templated, render, render_value, split_front_matter


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


@pytest.fixture
def prompt_tree(tmp_path: Path) -> Path:
    _write(
        tmp_path / "app/prompts/router/route.v2.j2",
        """
        ---
        owner: platform-team
        version: 2
        agent: router
        ---
        {% import "_macros.j2" as m %}Route this question: {{ question }}
        {% include "_partials/schema.j2" %}
        {{ m.shout("done") }}
        """,
    )
    _write(
        tmp_path / "app/prompts/router/_partials/schema.j2",
        """
        ---
        note: partial front matter is stripped too
        ---
        Reply as JSON with key "route".
        """,
    )
    _write(
        tmp_path / "shared/_macros.j2",
        """
        {% macro shout(text) %}{{ text | upper }}{% endmacro %}
        """,
    )
    _write(
        tmp_path / "app/prompts/router/system.v1.j2",
        """
        ---
        owner: overridden-by-prompt-file
        tone: terse
        ---
        You are the {{ agent_name }} router.{% include "_partials/schema.j2" %}
        """,
    )
    return tmp_path


SUITE = """
template_dirs: [shared]
prompts:
  router:
    file: app/prompts/router/route.v2.j2
    system_file: app/prompts/router/system.v1.j2
    metadata: {version: 3}
providers: [{id: m, type: mock, default_response: '{"route": "billing"}'}]
defaults:
  vars: {agent_name: FinPilot}
tests:
  - vars: {question: 'Why was I charged twice?'}
    assert: [{type: contains, value: billing}]
"""


def test_includes_imports_front_matter_and_metadata(prompt_tree: Path) -> None:
    suite = load_suite(_write(prompt_tree / "suite.yaml", SUITE))
    prompt = suite.get_prompt("router")
    assert prompt.metadata == {
        "owner": "platform-team",
        "version": 3,  # explicit YAML wins over front matter
        "agent": "router",
        "tone": "terse",  # from the system file's front matter
    }
    assert prompt.text.startswith('{% import "_macros.j2"')
    messages = build_messages(prompt, suite.case_vars(suite.tests[0]))
    assert messages[0]["role"] == "system"
    assert messages[0]["content"].startswith("You are the FinPilot router.")
    assert "partial front matter" not in messages[0]["content"]
    user = messages[1]["content"]
    assert "Route this question: Why was I charged twice?" in user
    assert 'Reply as JSON with key "route".' in user
    assert "DONE" in user
    assert "owner:" not in user

    result = run_suite(suite)
    assert result.ok
    assert result.prompt_metadata == {"router": prompt.metadata}
    assert json.loads(render_json(result))["prompt_metadata"]["router"]["agent"] == "router"
    html = render_html(result)
    assert ">Prompts<" in html
    assert "platform-team" in html


def test_template_dirs_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as exc:
        parse_suite("template_dirs: [nope]\nprompts: {p: hi}\ntests: [{}]\n", base_dir=tmp_path)
    (issue,) = exc.value.issues
    assert issue.location == "template_dirs"
    assert "template directory not found: nope" in issue.message


def test_missing_include_is_a_case_error(tmp_path: Path) -> None:
    _write(tmp_path / "p.j2", '{% include "missing.j2" %}')
    path = _write(
        tmp_path / "s.yaml",
        "prompts: {p: {file: p.j2}}\nproviders: [{id: m, type: mock}]\ntests: [{}]\n",
    )
    (case,) = run_suite(path).results
    assert case.status == "error"
    assert "template not found: 'missing.j2'" in (case.error or "")
    assert str(tmp_path) in (case.error or "")


def test_inline_templates_can_include_from_suite_dir(tmp_path: Path) -> None:
    _write(tmp_path / "part.j2", "PART {{ x }}")
    suite = parse_suite(
        "prompts: {p: 'A {% include \"part.j2\" %}'}\ntests: [{vars: {x: 1}}]\n",
        base_dir=tmp_path,
    )
    assert build_messages(suite.get_prompt("p"), {"x": 1})[-1]["content"] == "A PART 1"


def test_system_and_system_file_are_exclusive(tmp_path: Path) -> None:
    _write(tmp_path / "s.j2", "sys")
    with pytest.raises(ConfigError, match="at most one of 'system' or 'system_file'"):
        parse_suite(
            "prompts: {p: {template: hi, system: a, system_file: s.j2}}\ntests: [{}]\n",
            base_dir=tmp_path,
        )


def test_missing_system_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"cannot read system file 'nope\.j2'"):
        parse_suite(
            "prompts: {p: {template: hi, system_file: nope.j2}}\ntests: [{}]\n", base_dir=tmp_path
        )


@pytest.mark.parametrize(
    ("front", "error"),
    [("---\n[1, 2]\n---\nbody", "must be a mapping"), ("---\nkey: [\n---\nbody", "invalid YAML")],
)
def test_bad_front_matter(tmp_path: Path, front: str, error: str) -> None:
    (tmp_path / "p.j2").write_text(front, encoding="utf-8")
    with pytest.raises(ConfigError, match=error):
        parse_suite("prompts: {p: {file: p.j2}}\ntests: [{}]\n", base_dir=tmp_path)


def test_bad_front_matter_in_partial_is_left_in_place(tmp_path: Path) -> None:
    (tmp_path / "part.j2").write_text("---\n[1]\n---\nX", encoding="utf-8")
    assert render('{% include "part.j2" %}', {}, [tmp_path]) == "---\n[1]\n---\nX"


@pytest.mark.parametrize(
    ("text", "meta", "body"),
    [
        ("---\na: 1\n---\nbody", {"a": 1}, "body"),
        ("---\n---\nbody", {}, "body"),
        ("---\na: 1\n---", {"a": 1}, ""),
        ("no front matter\n---\n", {}, "no front matter\n---\n"),
        ("---\r\na: 1\r\n---\r\nbody", {"a": 1}, "body"),
    ],
)
def test_split_front_matter(text: str, meta: dict[str, int], body: str) -> None:
    assert split_front_matter(text) == (meta, body)


def test_messages_prompt(tmp_path: Path) -> None:
    _write(
        tmp_path / "shot.j2",
        """
        ---
        source: few-shot file
        ---
        Example answer for {{ topic }}
        """,
    )
    suite = parse_suite(
        """
prompts:
  fewshot:
    system: Be brief.
    messages:
      - {role: user, content: "Explain {{ topic }}"}
      - {role: assistant, file: shot.j2}
      - {role: user, content: "Now explain {{ other }}"}
providers: [{id: m, type: mock, responses: [{match: "Now explain tides", output: ok}]}]
tests:
  - vars: {topic: waves, other: tides}
    assert: [{type: equals, value: ok}]
""",
        base_dir=tmp_path,
    )
    prompt = suite.get_prompt("fewshot")
    assert prompt.metadata == {"source": "few-shot file"}
    assert prompt.text == ""
    messages = build_messages(prompt, {"topic": "waves", "other": "tides"})
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "Example answer for waves\n"
    result = run_suite(suite)
    assert result.ok
    assert result.results[0].rendered_prompt == "Now explain tides"


@pytest.mark.parametrize(
    ("prompt", "error"),
    [
        ("{template: a, messages: [{role: user, content: b}]}", "exactly one of 'template'"),
        ("{messages: []}", "'messages' must not be empty"),
        ("{messages: [{role: user}]}", "exactly one of 'content' or 'file'"),
        ("{messages: [{role: user, content: a, file: b}]}", "exactly one of 'content' or 'file'"),
        ("{messages: [{role: robot, content: a}]}", "Input should be 'system', 'user'"),
        ("{messages: [{role: user, file: nope.j2}]}", "cannot read message file"),
        ("{messages: [{role: user, content: '{{ x'}]}", "template syntax error"),
    ],
)
def test_messages_validation(tmp_path: Path, prompt: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        parse_suite(f"prompts: {{p: {prompt}}}\ntests: [{{}}]\n", base_dir=tmp_path)


def test_message_file_with_bad_front_matter(tmp_path: Path) -> None:
    (tmp_path / "m.j2").write_text("---\n- x\n---\nhi", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"message file 'm\.j2': YAML front matter must be"):
        parse_suite(
            "prompts: {p: {messages: [{role: user, file: m.j2}]}}\ntests: [{}]\n", base_dir=tmp_path
        )


def test_prompt_text_helpers() -> None:
    assert prompt_text([]) == ""
    assert prompt_text([{"role": "assistant", "content": "only"}]) == "only"
    parts = [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "x"}}]
    assert prompt_text([{"role": "user", "content": parts}]) == "hi"


def test_render_value() -> None:
    variables = {"expected": 5, "name": "Ann", "items": ["a"]}
    assert render_value("{{ expected }}", variables) == 5
    assert render_value("  {{ items }} ", variables) == ["a"]
    assert render_value("Hi {{ name }}", variables) == "Hi Ann"
    assert render_value("{{ a }} and {{ b }}", {"a": 1, "b": 2}) == "1 and 2"
    assert render_value({"value": "{{ expected }}", "n": [1, "{{ name }}"]}, variables) == {
        "value": 5,
        "n": [1, "Ann"],
    }
    assert render_value("plain {# not a comment #}", {}) == "plain {# not a comment #}"
    assert render_value(3, {}) == 3
    with pytest.raises(TemplateRenderError, match="'missing' is undefined"):
        render_value("{{ missing }}", {})
    with pytest.raises(TemplateRenderError, match="template error"):
        render_value("{{ 1 / }}", {})
    with pytest.raises(TemplateRenderError, match="'nope' is undefined"):
        render_value("x {{ nope }}", {})


def test_is_templated() -> None:
    assert is_templated("{{ x }}")
    assert is_templated("{% if x %}y{% endif %}")
    assert is_templated({"a": ["{{ x }}"]})
    assert not is_templated("regex {2,3} and {# x #}")
    assert not is_templated(5)
