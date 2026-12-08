"""Suite configuration models and the YAML loader."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from promptcheck.assertions import AssertionSpec, get_assertion
from promptcheck.errors import ConfigError, ConfigIssue
from promptcheck.template import check_template

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "llama3.2"
DEFAULT_PROVIDER_ID = "ollama"

ProviderType = Literal["openai_compat", "mock"]


class CheckedAssertionSpec(AssertionSpec):
    """An :class:`AssertionSpec` whose type and options are checked against the registry."""

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        try:
            get_assertion(value)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        return value

    @model_validator(mode="after")
    def _validate_options(self) -> CheckedAssertionSpec:
        registered = get_assertion(self.type)
        if registered.validator is not None:
            registered.validator(self)
        return self


class MockRule(BaseModel):
    """A mock provider rule: when ``match`` (a regex) is found in the prompt, reply ``output``."""

    model_config = ConfigDict(extra="forbid")

    match: str
    output: str
    ignore_case: bool = True

    @field_validator("match")
    @classmethod
    def _valid_regex(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"not a valid regular expression: {exc}") from None
        return value


class ProviderConfig(BaseModel):
    """A model endpoint to run prompts against."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: ProviderType = "openai_compat"
    base_url: str = DEFAULT_BASE_URL
    model: str | None = None
    api_key_env: str | None = None
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float = Field(default=60.0, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)
    # mock-only options
    responses: list[MockRule] = Field(default_factory=list)
    default_response: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _check_type_specific(self) -> ProviderConfig:
        if self.type == "openai_compat":
            if not self.model:
                raise ValueError("'model' is required for openai_compat providers")
            if self.responses or self.default_response is not None:
                raise ValueError(
                    "'responses'/'default_response' are only valid for type: mock providers"
                )
        return self


def default_provider() -> ProviderConfig:
    """The provider used when a suite declares none: local Ollama running ``llama3.2``."""
    return ProviderConfig(id=DEFAULT_PROVIDER_ID, type="openai_compat", model=DEFAULT_MODEL)


class PromptConfig(BaseModel):
    """A named prompt template, given inline (``template``) or loaded from ``file``."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    template: str | None = None
    file: str | None = None
    system: str | None = None

    @model_validator(mode="after")
    def _resolve(self, info: ValidationInfo) -> PromptConfig:
        if (self.template is None) == (self.file is None):
            raise ValueError("give exactly one of 'template' or 'file'")
        if self.file is not None:
            base = Path((info.context or {}).get("base_dir", "."))
            path = (base / self.file).resolve()
            try:
                self.template = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(f"cannot read prompt file {self.file!r}: {exc.strerror}") from None
        assert self.template is not None
        check_template(self.template)
        if self.system is not None:
            check_template(self.system)
        return self

    @property
    def text(self) -> str:
        """The template source (resolved from ``file`` when needed)."""
        return self.template or ""


class Case(BaseModel):
    """One test case: variables to render into the prompt plus assertions on the output."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    description: str | None = None
    vars: dict[str, Any] = Field(default_factory=dict)
    assertions: list[CheckedAssertionSpec] = Field(default_factory=list, alias="assert")


class Defaults(BaseModel):
    """Values merged into every test case."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    vars: dict[str, Any] = Field(default_factory=dict)
    assertions: list[CheckedAssertionSpec] = Field(default_factory=list, alias="assert")


class JudgeConfig(BaseModel):
    """Settings for ``llm_judge`` assertions."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    threshold: float = Field(default=4.0, ge=1.0, le=5.0)


class Suite(BaseModel):
    """A complete promptcheck suite."""

    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    plugins: list[str] = Field(default_factory=list)
    prompts: list[PromptConfig] = Field(min_length=1)
    providers: list[ProviderConfig] = Field(default_factory=lambda: [default_provider()])
    defaults: Defaults = Field(default_factory=Defaults)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    tests: list[Case] = Field(min_length=1)

    _path: Path | None = PrivateAttr(default=None)

    @field_validator("prompts", mode="before")
    @classmethod
    def _prompts_mapping(cls, value: Any) -> Any:
        if isinstance(value, dict):
            items: list[Any] = []
            for name, body in value.items():
                if isinstance(body, str):
                    items.append({"name": name, "template": body})
                elif isinstance(body, dict):
                    items.append({"name": name, **body})
                else:
                    items.append(body)
            return items
        return value

    @field_validator("prompts")
    @classmethod
    def _unique_prompts(cls, value: list[PromptConfig]) -> list[PromptConfig]:
        _ensure_unique([p.name for p in value], "prompt name")
        return value

    @field_validator("providers")
    @classmethod
    def _unique_providers(cls, value: list[ProviderConfig]) -> list[ProviderConfig]:
        if not value:
            raise ValueError("at least one provider is required (or omit 'providers')")
        _ensure_unique([p.id for p in value], "provider id")
        return value

    @model_validator(mode="after")
    def _judge_providers_exist(self) -> Suite:
        declared = ", ".join(self.provider_ids)
        if self.judge.provider is not None and self.judge.provider not in self.provider_ids:
            raise ValueError(
                f"judge.provider {self.judge.provider!r} is not a declared provider "
                f"(declared: {declared})"
            )
        located = [("defaults", self.defaults.assertions)] + [
            (f"tests[{i}]", case.assertions) for i, case in enumerate(self.tests)
        ]
        for where, specs in located:
            for j, spec in enumerate(specs):
                provider = spec.option("provider")
                if isinstance(provider, str) and provider not in self.provider_ids:
                    raise ValueError(
                        f"{where}.assert[{j}].provider {provider!r} is not a declared provider "
                        f"(declared: {declared})"
                    )
        return self

    # ------------------------------------------------------------------ helpers

    @property
    def path(self) -> Path | None:
        """The file this suite was loaded from, if any."""
        return self._path

    @property
    def name(self) -> str:
        """A short display name: the file name, else the description, else ``suite``."""
        if self._path is not None:
            return self._path.name
        return self.description or "suite"

    @property
    def prompt_names(self) -> list[str]:
        return [p.name for p in self.prompts]

    @property
    def provider_ids(self) -> list[str]:
        return [p.id for p in self.providers]

    def get_prompt(self, name: str) -> PromptConfig:
        for prompt in self.prompts:
            if prompt.name == name:
                return prompt
        raise KeyError(f"unknown prompt {name!r} (available: {', '.join(self.prompt_names)})")

    def get_provider(self, provider_id: str) -> ProviderConfig:
        for provider in self.providers:
            if provider.id == provider_id:
                return provider
        raise KeyError(
            f"unknown provider {provider_id!r} (available: {', '.join(self.provider_ids)})"
        )

    def case_vars(self, case: Case) -> dict[str, Any]:
        """Default vars overlaid with the case's own vars."""
        return {**self.defaults.vars, **case.vars}

    def case_assertions(self, case: Case) -> list[CheckedAssertionSpec]:
        """Default assertions followed by the case's own assertions."""
        return [*self.defaults.assertions, *case.assertions]

    @staticmethod
    def case_label(case: Case, index: int) -> str:
        return case.description or f"test #{index + 1}"


def _ensure_unique(values: Sequence[str], what: str) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for value in values:
        if value in seen:
            dupes.add(value)
        seen.add(value)
    if dupes:
        raise ValueError(f"duplicate {what}(s): {', '.join(sorted(dupes))}")


# ============================================================================ loading


def load_suite(path: str | Path) -> Suite:
    """Load and validate a suite from a YAML file.

    Raises:
        ConfigError: with one entry per problem, each naming the offending field and YAML line.
    """
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(source, [ConfigIssue("", f"cannot read file: {exc.strerror}")]) from None
    return parse_suite(text, base_dir=source.parent, source=source)


def parse_suite(
    text: str, *, base_dir: str | Path = ".", source: str | Path | None = None
) -> Suite:
    """Validate a suite given as YAML text. Relative paths resolve against ``base_dir``."""
    try:
        data = yaml.safe_load(text)
        node = yaml.compose(text)
    except yaml.YAMLError as exc:
        line = None
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            line = mark.line + 1
        problem = getattr(exc, "problem", None) or str(exc)
        issue = ConfigIssue("", f"YAML syntax error: {problem}", line)
        raise ConfigError(source, [issue]) from None

    if not isinstance(data, dict):
        raise ConfigError(
            source, [ConfigIssue("", "the suite must be a YAML mapping (key: value pairs)", 1)]
        )

    base = Path(base_dir)
    plugin_issues = load_plugins(data.get("plugins") or [], base, node)
    if plugin_issues:
        raise ConfigError(source, plugin_issues)

    try:
        suite = Suite.model_validate(data, context={"base_dir": base})
    except ValidationError as exc:
        raise ConfigError(source, _issues_from_validation(exc, node)) from None
    if source is not None:
        suite._path = Path(source)
    return suite


def load_plugins(plugins: Any, base_dir: Path, node: yaml.Node | None = None) -> list[ConfigIssue]:
    """Import plugin modules (dotted names or ``.py`` paths) so their assertions register."""
    if not isinstance(plugins, list):
        return [ConfigIssue("plugins", "must be a list of module names or .py paths")]
    issues: list[ConfigIssue] = []
    for index, entry in enumerate(plugins):
        loc = ("plugins", index)
        try:
            if not isinstance(entry, str) or not entry:
                raise ValueError("must be a module name or .py path")
            _import_plugin(entry, base_dir)
        except Exception as exc:
            issues.append(
                ConfigIssue(
                    format_location(loc),
                    f"cannot load plugin {entry!r}: {exc}",
                    _line_for(node, loc),
                )
            )
    return issues


def _import_plugin(entry: str, base_dir: Path) -> None:
    if entry.endswith(".py"):
        path = (base_dir / entry).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"no such file {path}")
        module_name = f"promptcheck_plugin_{abs(hash(str(path)))}"
        if module_name in sys.modules:
            return
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[module_name]
            raise
        return
    with _sys_path(base_dir):
        importlib.import_module(entry)


@contextmanager
def _sys_path(directory: Path) -> Iterator[None]:
    entry = str(directory.resolve())
    sys.path.insert(0, entry)
    try:
        yield
    finally:
        with suppress(ValueError):
            sys.path.remove(entry)


# ============================================================================ error reporting


def format_location(loc: Sequence[str | int]) -> str:
    """Turn a pydantic location tuple into ``tests[2].assert[0].value`` form."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out


_FRIENDLY = {
    "extra_forbidden": "unknown field (check the spelling)",
    "missing": "required field is missing",
}


def _issues_from_validation(exc: ValidationError, node: yaml.Node | None) -> list[ConfigIssue]:
    issues: list[ConfigIssue] = []
    for err in exc.errors(include_url=False):
        loc = tuple(err["loc"])
        message = _FRIENDLY.get(err["type"], err["msg"])
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        if message.startswith("Assertion failed, "):
            message = message[len("Assertion failed, ") :]
        issues.append(ConfigIssue(format_location(loc), message, _line_for(node, loc)))
    return issues


def _line_for(node: yaml.Node | None, loc: Sequence[str | int]) -> int | None:
    """Best-effort YAML line (1-based) for a location.

    Mapping keys resolve to the line of the key itself; when the path leaves the document (e.g. a
    missing field) the deepest node found is used.
    """
    if node is None:
        return None
    current: yaml.Node = node
    line = int(node.start_mark.line)
    for part in loc:
        child: yaml.Node | None = None
        if isinstance(current, yaml.MappingNode):
            if isinstance(part, int):
                if 0 <= part < len(current.value):
                    key_node, child = current.value[part]
                    line = int(key_node.start_mark.line)
            else:
                for key_node, value_node in current.value:
                    if getattr(key_node, "value", None) == part:
                        child = value_node
                        line = int(key_node.start_mark.line)
                        break
        elif (
            isinstance(current, yaml.SequenceNode)
            and isinstance(part, int)
            and 0 <= part < len(current.value)
        ):
            child = current.value[part]
            line = int(child.start_mark.line)
        if child is None:
            break
        current = child
    return line + 1
