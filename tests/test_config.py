from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from promptcheck.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    Suite,
    format_location,
    load_suite,
    parse_suite,
)
from promptcheck.errors import ConfigError

WriteSuite = Callable[..., Path]


def _issues(exc: pytest.ExceptionInfo[ConfigError]) -> list[str]:
    return [issue.format() for issue in exc.value.issues]


def test_loads_mapping_prompts_and_defaults(mock_suite_path: Path) -> None:
    suite = load_suite(mock_suite_path)
    assert suite.prompt_names == ["greet", "shout"]
    assert suite.provider_ids == ["mock"]
    assert suite.get_prompt("shout").system == "You are loud."
    assert suite.name == "suite.yaml"
    assert suite.path == mock_suite_path
    case = suite.tests[0]
    assert suite.case_vars(case) == {"name": "Alice"}
    assert [a.type for a in suite.case_assertions(case)] == ["max_length", "icontains"]


def test_list_prompts_and_prompt_file(write_suite: WriteSuite, tmp_path: Path) -> None:
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "p.txt").write_text("From file {{x}}", encoding="utf-8")
    path = write_suite(
        """
        prompts:
          - name: a
            file: prompts/p.txt
          - name: b
            template: inline {{x}}
        tests:
          - vars: {x: 1}
        """
    )
    suite = load_suite(path)
    assert suite.get_prompt("a").text == "From file {{x}}"
    assert suite.get_prompt("b").text == "inline {{x}}"


def test_default_provider_is_local_ollama() -> None:
    suite = parse_suite("prompts: {p: hi}\ntests: [{}]\n")
    (provider,) = suite.providers
    assert provider.type == "openai_compat"
    assert provider.base_url == DEFAULT_BASE_URL
    assert provider.model == DEFAULT_MODEL
    assert suite.name == "suite"
    assert suite.case_label(suite.tests[0], 0) == "test #1"


def test_name_falls_back_to_description() -> None:
    suite = parse_suite("description: demo\nprompts: {p: hi}\ntests: [{}]\n")
    assert suite.name == "demo"


def test_unknown_field_points_to_line(write_suite: WriteSuite) -> None:
    path = write_suite(
        """
        prompts: {p: hi}
        tests:
          - description: one
            asert:
              - type: contains
                value: x
        """
    )
    with pytest.raises(ConfigError) as exc:
        load_suite(path)
    assert _issues(exc) == ["tests[0].asert (line 5): unknown field (check the spelling)"]
    assert str(path) in str(exc.value)


def test_unknown_assertion_type(write_suite: WriteSuite) -> None:
    path = write_suite(
        """
        prompts: {p: hi}
        tests:
          - assert:
              - type: containz
                value: x
        """
    )
    with pytest.raises(ConfigError) as exc:
        load_suite(path)
    (issue,) = exc.value.issues
    assert issue.location == "tests[0].assert[0].type"
    assert issue.line == 5
    assert "unknown assertion type 'containz'" in issue.message
    assert "contains" in issue.message


def test_bad_assertion_value(write_suite: WriteSuite) -> None:
    path = write_suite(
        """
        prompts: {p: hi}
        defaults:
          assert:
            - type: max_length
              value: -3
        tests:
          - assert:
              - type: regex
                value: "("
        """
    )
    with pytest.raises(ConfigError) as exc:
        load_suite(path)
    issues = _issues(exc)
    assert len(issues) == 2
    assert issues[0].startswith("defaults.assert[0] (line 5): 'max_length' needs 'value'")
    assert issues[1].startswith("tests[0].assert[0] (line 9): 'regex' value is not a valid")


def test_missing_required_sections() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_suite("description: nothing\n", source="x.yaml")
    assert _issues(exc) == [
        "prompts (line 1): required field is missing",
        "tests (line 1): required field is missing",
    ]


def test_prompt_needs_exactly_one_source() -> None:
    with pytest.raises(ConfigError, match="exactly one of 'template' or 'file'"):
        parse_suite("prompts: [{name: p}]\ntests: [{}]\n")
    with pytest.raises(ConfigError, match="exactly one of 'template' or 'file'"):
        parse_suite("prompts: [{name: p, template: a, file: b}]\ntests: [{}]\n")


def test_missing_prompt_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"cannot read prompt file 'nope\.txt'"):
        parse_suite("prompts: {p: {file: nope.txt}}\ntests: [{}]\n", base_dir=tmp_path)


def test_bad_template_syntax() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_suite("prompts: {p: 'hi {{ name'}\ntests: [{}]\n")
    (issue,) = exc.value.issues
    assert issue.location == "prompts[0]"
    assert "template syntax error" in issue.message


def test_bad_system_template_syntax() -> None:
    with pytest.raises(ConfigError, match="template syntax error"):
        parse_suite("prompts: {p: {template: ok, system: '{% if %}'}}\ntests: [{}]\n")


def test_prompt_entry_wrong_type() -> None:
    with pytest.raises(ConfigError, match=r"prompts\[0\]"):
        parse_suite("prompts: {p: 3}\ntests: [{}]\n")


def test_duplicate_prompt_and_provider_names() -> None:
    text = """
prompts:
  - {name: a, template: x}
  - {name: a, template: y}
providers:
  - {id: m, type: mock}
  - {id: m, type: mock}
tests: [{}]
"""
    with pytest.raises(ConfigError) as exc:
        parse_suite(text)
    messages = [i.message for i in exc.value.issues]
    assert "duplicate prompt name(s): a" in messages
    assert "duplicate provider id(s): m" in messages


def test_empty_providers_list_rejected() -> None:
    with pytest.raises(ConfigError, match="at least one provider"):
        parse_suite("prompts: {p: x}\nproviders: []\ntests: [{}]\n")


def test_openai_compat_requires_model() -> None:
    with pytest.raises(ConfigError, match="'model' is required"):
        parse_suite("prompts: {p: x}\nproviders: [{id: o}]\ntests: [{}]\n")


def test_mock_options_rejected_on_openai_provider() -> None:
    text = "prompts: {p: x}\nproviders: [{id: o, model: m, default_response: hi}]\ntests: [{}]\n"
    with pytest.raises(ConfigError, match="only valid for type: mock"):
        parse_suite(text)


def test_invalid_provider_type_and_temperature() -> None:
    text = "prompts: {p: x}\nproviders: [{id: o, type: gpt, temperature: 5}]\ntests: [{}]\n"
    with pytest.raises(ConfigError) as exc:
        parse_suite(text)
    locations = {i.location for i in exc.value.issues}
    assert {"providers[0].type", "providers[0].temperature"} <= locations


def test_invalid_mock_regex() -> None:
    text = (
        "prompts: {p: x}\n"
        "providers: [{id: m, type: mock, responses: [{match: '[', output: y}]}]\n"
        "tests: [{}]\n"
    )
    with pytest.raises(ConfigError, match="not a valid regular expression"):
        parse_suite(text)


def test_judge_provider_must_exist() -> None:
    text = (
        "prompts: {p: x}\nproviders: [{id: m, type: mock}]\njudge: {provider: gpt}\ntests: [{}]\n"
    )
    with pytest.raises(ConfigError, match=r"judge\.provider 'gpt' is not a declared provider"):
        parse_suite(text)


def test_yaml_syntax_error_has_line() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_suite("prompts:\n  p: [unclosed\ntests: []\n")
    (issue,) = exc.value.issues
    assert issue.message.startswith("YAML syntax error")
    assert issue.line is not None


def test_non_mapping_document() -> None:
    with pytest.raises(ConfigError, match="must be a YAML mapping"):
        parse_suite("- just\n- a list\n")


def test_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read file"):
        load_suite(tmp_path / "missing.yaml")


def test_get_prompt_and_provider_unknown(mock_suite_path: Path) -> None:
    suite = load_suite(mock_suite_path)
    with pytest.raises(KeyError, match="unknown prompt"):
        suite.get_prompt("nope")
    with pytest.raises(KeyError, match="unknown provider"):
        suite.get_provider("nope")


def test_plugins_from_file_register_assertions(write_suite: WriteSuite, tmp_path: Path) -> None:
    (tmp_path / "checks.py").write_text(
        "from promptcheck import register_assertion\n"
        "@register_assertion('shorter_than_ten', override=True)\n"
        "def f(output, spec, ctx):\n"
        "    return len(output) < 10\n",
        encoding="utf-8",
    )
    path = write_suite(
        """
        plugins: [checks.py]
        prompts: {p: hi}
        tests:
          - assert: [{type: shorter_than_ten}]
        """
    )
    suite = load_suite(path)
    assert suite.tests[0].assertions[0].type == "shorter_than_ten"
    # loading again reuses the already imported module
    assert isinstance(load_suite(path), Suite)


def test_plugins_from_module(write_suite: WriteSuite, tmp_path: Path) -> None:
    (tmp_path / "my_plugin_mod.py").write_text(
        "from promptcheck import register_assertion\n"
        "@register_assertion('from_module_plugin', override=True)\n"
        "def f(output, spec, ctx):\n"
        "    return True\n",
        encoding="utf-8",
    )
    path = write_suite(
        """
        plugins: [my_plugin_mod]
        prompts: {p: hi}
        tests:
          - assert: [{type: from_module_plugin}]
        """
    )
    assert load_suite(path).tests[0].assertions[0].type == "from_module_plugin"


def test_plugin_errors(write_suite: WriteSuite, tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    path = write_suite(
        """
        plugins:
          - missing.py
          - broken.py
          - no_such_module_xyz
          - 42
        prompts: {p: hi}
        tests: [{}]
        """
    )
    with pytest.raises(ConfigError) as exc:
        load_suite(path)
    issues = exc.value.issues
    assert [i.location for i in issues] == ["plugins[0]", "plugins[1]", "plugins[2]", "plugins[3]"]
    assert issues[0].line == 3
    assert "no such file" in issues[0].message
    assert "boom" in issues[1].message
    assert "must be a module name" in issues[3].message


def test_plugins_must_be_list() -> None:
    with pytest.raises(ConfigError, match="must be a list"):
        parse_suite("plugins: x.py\nprompts: {p: hi}\ntests: [{}]\n")


@pytest.mark.parametrize(
    ("loc", "expected"),
    [
        (("tests", 2, "assert", 0, "value"), "tests[2].assert[0].value"),
        ((), ""),
        (("prompts",), "prompts"),
    ],
)
def test_format_location(loc: tuple[str | int, ...], expected: str) -> None:
    assert format_location(loc) == expected


def test_config_error_without_source() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_suite("prompts: {p: hi}\n")
    assert str(exc.value).startswith("Invalid suite (1 problem):")
