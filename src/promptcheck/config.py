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

import jsonschema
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
from promptcheck.assertions.base import spec_is_templated
from promptcheck.datasets import DatasetError, DatasetRow, load_dataset
from promptcheck.errors import ConfigError, ConfigIssue
from promptcheck.images import resolve_image
from promptcheck.providers.registry import get_provider_type
from promptcheck.template import check_template, split_front_matter
from promptcheck.types import Usage

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "llama3.2"
DEFAULT_PROVIDER_ID = "ollama"

ProviderType = str
"""A provider type name registered with :func:`promptcheck.providers.register_provider`."""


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
        # Options with {{ templates }} are validated after rendering, when the case runs.
        if registered.validator is not None and not spec_is_templated(self):
            registered.validator(self)
        return self


class MockToolCall(BaseModel):
    """A canned tool call returned by a mock rule."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    arguments: dict[str, Any] | str = Field(default_factory=dict)
    id: str | None = None


class MockRule(BaseModel):
    """A mock provider rule: when ``match`` (a regex) is found in the prompt, reply ``output``."""

    model_config = ConfigDict(extra="forbid")

    match: str
    output: str = ""
    ignore_case: bool = True
    tool_calls: list[MockToolCall] = Field(default_factory=list)
    usage: Usage | None = None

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
    type: ProviderType = Field(default="openai_compat", min_length=1)
    base_url: str = DEFAULT_BASE_URL
    model: str | None = None
    api_key_env: str | None = None
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float = Field(default=60.0, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    response_format: Any = None
    # mock-only options
    responses: list[MockRule] = Field(default_factory=list)
    default_response: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("type")
    @classmethod
    def _registered_type(cls, value: str) -> str:
        try:
            get_provider_type(value)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        return value

    @field_validator("response_format")
    @classmethod
    def _response_format(cls, value: Any) -> dict[str, Any] | None:
        return normalize_response_format(value)

    @model_validator(mode="after")
    def _check_type_specific(self) -> ProviderConfig:
        provider_cls = get_provider_type(self.type)
        provider_cls.validate_config(self)
        if self.type != "mock" and (self.responses or self.default_response is not None):
            raise ValueError(
                "'responses'/'default_response' are only valid for type: mock providers"
            )
        return self


def default_provider() -> ProviderConfig:
    """The provider used when a suite declares none: local Ollama running ``llama3.2``."""
    return ProviderConfig(id=DEFAULT_PROVIDER_ID, type="openai_compat", model=DEFAULT_MODEL)


def normalize_response_format(value: Any) -> dict[str, Any] | None:
    """Turn the suite's ``response_format`` into the OpenAI wire format.

    Accepts ``json_object``/``text``, ``{json_schema: {name, schema, strict}}``, or an
    OpenAI-style mapping that already has a ``type``.
    """
    if value is None:
        return None
    if value in ("json_object", "text"):
        return {"type": value}
    if isinstance(value, dict) and "type" in value:
        return dict(value)
    if isinstance(value, dict) and set(value) == {"json_schema"}:
        spec = value["json_schema"]
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a 'schema' mapping")
        unknown = set(spec) - {"name", "schema", "strict", "description"}
        if unknown:
            raise ValueError(
                f"unknown response_format.json_schema key(s): {', '.join(sorted(unknown))}"
            )
        try:
            jsonschema.validators.validator_for(spec["schema"]).check_schema(spec["schema"])
        except jsonschema.SchemaError as exc:
            raise ValueError(
                f"response_format schema is not a valid JSON Schema: {exc.message}"
            ) from None
        return {"type": "json_schema", "json_schema": {"name": "response", **spec}}
    raise ValueError(
        "response_format must be 'json_object', 'text', {json_schema: {name, schema, strict}} "
        "or an OpenAI-style mapping with a 'type'"
    )


def normalize_tools(value: Any, where: str = "tools") -> list[dict[str, Any]]:
    """Validate tool definitions; ``{name, description, parameters}`` shorthand is wrapped."""
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list of tool definitions")
    tools: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{where}[{index}] must be a mapping")
        tool = item if "function" in item else {"type": "function", "function": item}
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ValueError(f"{where}[{index}] needs a function 'name'")
        if "parameters" in function and not isinstance(function["parameters"], dict):
            raise ValueError(f"{where}[{index}].parameters must be a JSON Schema mapping")
        tools.append(
            {"type": tool.get("type", "function"), **{k: v for k, v in tool.items() if k != "type"}}
        )
    return tools


def normalize_tool_choice(value: Any) -> Any:
    """``auto``/``none``/``required`` pass through; any other string names a tool."""
    if value is None or value in ("auto", "none", "required") or isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        return {"type": "function", "function": {"name": value}}
    raise ValueError("tool_choice must be auto, none, required, a tool name or a mapping")


def _read_template_file(base: Path, relative: str, what: str) -> tuple[dict[str, Any], str, Path]:
    """Read a template file relative to ``base``; return (front matter, body, resolved path)."""
    path = (base / relative).resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {what} {relative!r}: {exc.strerror}") from None
    try:
        front_matter, body = split_front_matter(text)
    except ValueError as exc:
        raise ValueError(f"{what} {relative!r}: {exc}") from None
    return front_matter, body, path


class MessageSpec(BaseModel):
    """One message of a multi-turn prompt: a ``role`` and inline ``content`` or a ``file``."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str | None = None
    file: str | None = None

    _front_matter: dict[str, Any] = PrivateAttr(default_factory=dict)
    _directory: Path | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _resolve(self, info: ValidationInfo) -> MessageSpec:
        if (self.content is None) == (self.file is None):
            raise ValueError("give exactly one of 'content' or 'file'")
        if self.file is not None:
            base = Path((info.context or {}).get("base_dir", "."))
            front_matter, body, path = _read_template_file(base, self.file, "message file")
            self.content = body
            self._front_matter = front_matter
            self._directory = path.parent
        assert self.content is not None
        check_template(self.content)
        return self

    @property
    def text(self) -> str:
        """The message template (resolved from ``file`` when needed)."""
        return self.content or ""


class PromptConfig(BaseModel):
    """A named prompt: a single user ``template`` (inline or ``file``) or a list of ``messages``.

    An optional system message comes from ``system`` (inline) or ``system_file``. Template files may
    start with YAML front matter, which is merged into ``metadata`` (explicit keys win).
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    template: str | None = None
    file: str | None = None
    messages: list[MessageSpec] | None = None
    system: str | None = None
    system_file: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    response_format: Any = None
    tools: list[dict[str, Any]] | None = None
    tools_file: str | None = None
    tool_choice: Any = None

    _search_path: tuple[str, ...] = PrivateAttr(default=())

    @model_validator(mode="after")
    def _resolve(self, info: ValidationInfo) -> PromptConfig:
        given = [k for k in ("template", "file", "messages") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of 'template' or 'file' (or 'messages')")
        if self.system is not None and self.system_file is not None:
            raise ValueError("give at most one of 'system' or 'system_file'")
        if self.messages is not None and not self.messages:
            raise ValueError("'messages' must not be empty")

        context = info.context or {}
        base = Path(context.get("base_dir", "."))
        directories: list[Path] = []
        front_matter: dict[str, Any] = {}

        if self.file is not None:
            meta, body, path = _read_template_file(base, self.file, "prompt file")
            self.template = body
            directories.append(path.parent)
            front_matter.update(meta)
        if self.system_file is not None:
            meta, body, path = _read_template_file(base, self.system_file, "system file")
            self.system = body
            directories.append(path.parent)
            front_matter = {**meta, **front_matter}
        for message in self.messages or []:
            if message._directory is not None:
                directories.append(message._directory)
            front_matter = {**message._front_matter, **front_matter}

        directories.extend(Path(d) for d in context.get("template_dirs", ()))
        directories.append(base.resolve())
        self._search_path = tuple(dict.fromkeys(str(d) for d in directories))
        self.metadata = {**front_matter, **self.metadata}

        if self.template is not None:
            check_template(self.template)
        if self.system is not None:
            check_template(self.system)
        self._resolve_structured_output(base)
        return self

    def _resolve_structured_output(self, base: Path) -> None:
        self.response_format = normalize_response_format(self.response_format)
        if self.tools is not None and self.tools_file is not None:
            raise ValueError("give at most one of 'tools' or 'tools_file'")
        if self.tools_file is not None:
            path = (base / self.tools_file).resolve()
            try:
                loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            except OSError as exc:
                raise ValueError(
                    f"cannot read tools file {self.tools_file!r}: {exc.strerror}"
                ) from None
            except yaml.YAMLError as exc:
                raise ValueError(
                    f"tools file {self.tools_file!r} is not valid YAML/JSON: {exc}"
                ) from None
            if isinstance(loaded, dict) and "tools" in loaded:
                loaded = loaded["tools"]
            self.tools = normalize_tools(loaded, f"tools file {self.tools_file!r}")
        elif self.tools is not None:
            self.tools = normalize_tools(self.tools)
        self.tool_choice = normalize_tool_choice(self.tool_choice)
        if isinstance(self.tool_choice, dict) and self.tools is not None:
            chosen = (self.tool_choice.get("function") or {}).get("name")
            names = [t["function"]["name"] for t in self.tools]
            if chosen is not None and chosen not in names:
                raise ValueError(
                    f"tool_choice {chosen!r} is not one of the tools: {', '.join(names)}"
                )
        if self.tool_choice is not None and self.tools is None:
            raise ValueError("'tool_choice' needs 'tools' or 'tools_file'")

    @property
    def text(self) -> str:
        """The user template source (resolved from ``file`` when needed); empty for ``messages``."""
        return self.template or ""

    @property
    def search_path(self) -> tuple[str, ...]:
        """Directories searched by ``{% include %}`` and ``{% import %}``."""
        return self._search_path


def _resolve_images(value: list[str], info: ValidationInfo) -> list[str]:
    base = Path((info.context or {}).get("base_dir", "."))
    resolved: list[str] = []
    for index, ref in enumerate(value):
        try:
            resolved.append(resolve_image(ref, base))
        except ValueError as exc:
            raise ValueError(f"images[{index}]: {exc}") from None
    return resolved


class Case(BaseModel):
    """One test case: variables to render into the prompt plus assertions on the output."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    description: str | None = None
    vars: dict[str, Any] = Field(default_factory=dict)
    assertions: list[CheckedAssertionSpec] = Field(default_factory=list, alias="assert")
    expected: Any = None
    tags: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)
    repeat: int | None = Field(default=None, ge=1)
    min_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("tags", mode="before")
    @classmethod
    def _tags(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @field_validator("images")
    @classmethod
    def _images(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return _resolve_images(value, info)


class Defaults(BaseModel):
    """Values merged into every test case."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    vars: dict[str, Any] = Field(default_factory=dict)
    assertions: list[CheckedAssertionSpec] = Field(default_factory=list, alias="assert")
    images: list[str] = Field(default_factory=list)

    @field_validator("images")
    @classmethod
    def _images(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return _resolve_images(value, info)


class AssertionThreshold(BaseModel):
    """Aggregate requirements for one assertion type across a prompt × provider group."""

    model_config = ConfigDict(extra="forbid")

    mean_score: float | None = None
    min_score: float | None = None
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class Thresholds(BaseModel):
    """Rate-based gates. When present, they decide the exit code instead of "any failure"."""

    model_config = ConfigDict(extra="forbid")

    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    per_tag: dict[str, float] = Field(default_factory=dict)
    assertions: dict[str, AssertionThreshold] = Field(default_factory=dict)
    latency_p95_ms: float | None = Field(default=None, gt=0)

    @field_validator("per_tag")
    @classmethod
    def _rates(cls, value: dict[str, float]) -> dict[str, float]:
        bad = [tag for tag, rate in value.items() if not 0.0 <= rate <= 1.0]
        if bad:
            raise ValueError(f"per_tag rates must be between 0 and 1: {', '.join(bad)}")
        return value

    @field_validator("assertions")
    @classmethod
    def _known_assertions(
        cls, value: dict[str, AssertionThreshold]
    ) -> dict[str, AssertionThreshold]:
        for name in value:
            try:
                get_assertion(name)
            except KeyError as exc:
                raise ValueError(str(exc.args[0])) from None
        return value


class ReplayConfig(BaseModel):
    """llm-replay settings for the suite (``promptcheck-cli[replay]``)."""

    model_config = ConfigDict(extra="forbid")

    cassette: str | None = None
    mode: Literal["auto", "record", "replay", "off"] = "auto"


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
    template_dirs: list[str] = Field(default_factory=list)
    prompts: list[PromptConfig] = Field(min_length=1)
    providers: list[ProviderConfig] = Field(default_factory=lambda: [default_provider()])
    defaults: Defaults = Field(default_factory=Defaults)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    tests: list[Case] = Field(min_length=1)
    tests_file: list[str] = Field(default_factory=list)
    repeat: int = Field(default=1, ge=1)
    min_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    thresholds: Thresholds | None = None
    replay: ReplayConfig | None = None

    _path: Path | None = PrivateAttr(default=None)

    @field_validator("tests_file", mode="before")
    @classmethod
    def _tests_file_list(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @field_validator("template_dirs")
    @classmethod
    def _template_dirs_exist(cls, value: list[str], info: ValidationInfo) -> list[str]:
        base = Path((info.context or {}).get("base_dir", "."))
        missing = [d for d in value if not (base / d).is_dir()]
        if missing:
            raise ValueError(f"template directory not found: {', '.join(missing)}")
        return value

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

    def case_variables(self, case: Case) -> dict[str, Any]:
        """Variables for templates and assertion options: vars plus ``expected`` when set."""
        variables = self.case_vars(case)
        if case.expected is not None:
            variables["expected"] = case.expected
        return variables

    def case_images(self, case: Case) -> list[str]:
        """Default images followed by the case's own images."""
        return [*self.defaults.images, *case.images]

    def case_repeat(self, case: Case) -> int:
        return case.repeat if case.repeat is not None else self.repeat

    def case_min_pass_rate(self, case: Case) -> float:
        return case.min_pass_rate if case.min_pass_rate is not None else self.min_pass_rate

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

    template_dirs = data.get("template_dirs")
    context: dict[str, Any] = {"base_dir": base}
    if isinstance(template_dirs, list):
        context["template_dirs"] = [
            (base / d).resolve() for d in template_dirs if isinstance(d, str)
        ]
    rows, offset = _load_datasets(data, base, node, source)
    try:
        suite = Suite.model_validate(data, context=context)
    except ValidationError as exc:
        raise ConfigError(source, _issues_from_validation(exc, node, rows, offset)) from None
    if source is not None:
        suite._path = Path(source)
    return suite


def _load_datasets(
    data: dict[str, Any], base: Path, node: yaml.Node | None, source: str | Path | None
) -> tuple[list[DatasetRow], int]:
    """Append the cases of every ``tests_file`` to ``data['tests']`` (in place).

    Returns the loaded rows and the index of the first one in ``tests``.
    """
    files = data.get("tests_file")
    names = [files] if isinstance(files, str) else files
    inline = data.get("tests")
    if inline is None:
        inline = []
    if not names or not isinstance(names, list) or not isinstance(inline, list):
        return [], 0
    rows: list[DatasetRow] = []
    issues: list[ConfigIssue] = []
    for index, name in enumerate(names):
        if not isinstance(name, str):
            continue  # reported by validation
        try:
            rows.extend(load_dataset(name, base))
        except DatasetError as exc:
            if exc.line is None:
                loc: tuple[str | int, ...] = (
                    ("tests_file",)
                    if isinstance(files, str)
                    else (
                        "tests_file",
                        index,
                    )
                )
                issues.append(
                    ConfigIssue(format_location(loc), f"{name}: {exc}", _line_for(node, loc))
                )
            else:
                issues.append(ConfigIssue(name, str(exc), exc.line))
    if issues:
        raise ConfigError(source, issues)
    data["tests"] = [*inline, *(row.case for row in rows)]
    return rows, len(inline)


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


def _issues_from_validation(
    exc: ValidationError,
    node: yaml.Node | None,
    rows: Sequence[DatasetRow] = (),
    offset: int = 0,
) -> list[ConfigIssue]:
    issues: list[ConfigIssue] = []
    for err in exc.errors(include_url=False):
        loc = tuple(err["loc"])
        message = _FRIENDLY.get(err["type"], err["msg"])
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        if message.startswith("Assertion failed, "):
            message = message[len("Assertion failed, ") :]
        if (
            rows
            and len(loc) >= 2
            and loc[0] == "tests"
            and isinstance(loc[1], int)
            and offset <= loc[1] < offset + len(rows)
        ):
            row = rows[loc[1] - offset]
            rest = format_location(loc[2:])
            where = f"{row.source} row {row.row}" + (f", {rest}" if rest else "")
            issues.append(ConfigIssue(where, message, row.line))
            continue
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
