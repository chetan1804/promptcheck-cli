"""Assertion primitives: the spec model, results, evaluation context and the registry."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from promptcheck.template import is_templated, render_value
from promptcheck.types import CompletionResponse, Message

Messages: TypeAlias = list[Message]
JudgeFn: TypeAlias = Callable[[str | None, Messages], Awaitable[str]]
"""Sends ``messages`` to a judge provider (``None`` = the default) and returns its reply."""


class AssertionSpec(BaseModel):
    """One entry of a test's ``assert`` list.

    Built-in assertions read ``value`` (``llm_judge`` also reads ``threshold``, ``rubric`` and
    ``provider``). Unknown keys are kept so custom assertions can define their own options;
    read them with :meth:`option`.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    type: str = Field(min_length=1)
    value: Any = None
    threshold: float | None = None

    def option(self, name: str, default: Any = None) -> Any:
        """Return a declared field or an extra key from the YAML entry."""
        if name in type(self).model_fields:
            return getattr(self, name)
        extra = self.model_extra or {}
        return extra.get(name, default)


class AssertionResult(BaseModel):
    """Outcome of evaluating one assertion against one model output."""

    type: str
    passed: bool
    message: str = ""
    score: float | None = None


@dataclass
class AssertionContext:
    """Information about the test case available to assertions."""

    vars: dict[str, Any] = field(default_factory=dict)
    prompt: str = ""
    latency_ms: float | None = None
    provider_id: str = ""
    prompt_name: str = ""
    test_description: str = ""
    judge: JudgeFn | None = None
    judge_threshold: float = 4.0
    response: CompletionResponse | None = None
    """The full provider response: ``tool_calls``, ``usage``, ``cost_usd`` and ``raw``."""
    expected: Any = None
    """The case's ``expected`` value, if it has one."""
    tags: list[str] = field(default_factory=list)


AssertionReturn: TypeAlias = AssertionResult | bool
AssertionFn: TypeAlias = Callable[
    [str, AssertionSpec, AssertionContext], "AssertionReturn | Awaitable[AssertionReturn]"
]
Validator: TypeAlias = Callable[[AssertionSpec], None]


@dataclass(frozen=True)
class RegisteredAssertion:
    name: str
    fn: AssertionFn
    validator: Validator | None = None
    description: str = ""


_REGISTRY: dict[str, RegisteredAssertion] = {}


def register_assertion(
    name: str | None = None,
    *,
    validator: Validator | None = None,
    override: bool = False,
) -> Callable[[AssertionFn], AssertionFn]:
    """Register a function as an assertion type usable from YAML.

    The function receives ``(output, spec, ctx)`` and returns an :class:`AssertionResult` or a plain
    ``bool``. It may be ``async``. ``validator`` is called with the spec while the suite is loaded
    and should raise ``ValueError`` for bad configuration.

    Example::

        @register_assertion("word_count_max")
        def word_count_max(output, spec, ctx):
            return len(output.split()) <= int(spec.value)
    """

    def decorator(fn: AssertionFn) -> AssertionFn:
        key = name or fn.__name__
        if key in _REGISTRY and not override and _REGISTRY[key].fn is not fn:
            raise ValueError(
                f"assertion type {key!r} is already registered; pass override=True to replace it"
            )
        doc = inspect.getdoc(fn) or ""
        _REGISTRY[key] = RegisteredAssertion(
            name=key, fn=fn, validator=validator, description=doc.splitlines()[0] if doc else ""
        )
        return fn

    return decorator


def unregister_assertion(name: str) -> None:
    """Remove an assertion type from the registry (mainly useful in tests)."""
    _REGISTRY.pop(name, None)


def get_assertion(name: str) -> RegisteredAssertion:
    """Look up a registered assertion, raising ``KeyError`` with the known names on failure."""
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown assertion type {name!r} (known: {known})") from None


def available_assertions() -> dict[str, RegisteredAssertion]:
    """Return a copy of the registry, keyed by assertion type."""
    return dict(sorted(_REGISTRY.items()))


def spec_is_templated(spec: AssertionSpec) -> bool:
    """True if any option (besides ``type``) contains ``{{`` or ``{%``."""
    data = spec.model_dump()
    data.pop("type", None)
    return is_templated(data)


def render_spec(spec: AssertionSpec, variables: Mapping[str, Any]) -> AssertionSpec:
    """Render templated option values with the case variables, then run the type's validator.

    A value that is a single ``{{ expression }}`` keeps its native type (so ``equals: "{{
    expected }}"`` can compare numbers). If the assertion type rejects that, for example
    ``contains`` with a number, the options are rendered again as plain text.

    Raises:
        TemplateRenderError: if an option cannot be rendered.
        ValueError: if the rendered options are invalid for the assertion type.
    """
    if not spec_is_templated(spec):
        return spec
    data = spec.model_dump()
    registered = _REGISTRY.get(spec.type)

    def build(native: bool) -> AssertionSpec:
        rendered = {
            k: v if k == "type" else render_value(v, variables, native=native)
            for k, v in data.items()
        }
        result = AssertionSpec.model_validate(rendered)
        if registered is not None and registered.validator is not None:
            registered.validator(result)
        return result

    try:
        return build(native=True)
    except ValueError as first:  # includes pydantic's ValidationError
        try:
            return build(native=False)
        except ValueError:
            raise first from None


async def evaluate_assertion(
    spec: AssertionSpec, output: str, ctx: AssertionContext
) -> AssertionResult:
    """Run one assertion, normalising its return value and converting exceptions into failures."""
    try:
        registered = get_assertion(spec.type)
        outcome = registered.fn(output, spec, ctx)
        if inspect.isawaitable(outcome):
            outcome = await outcome
    except Exception as exc:
        return AssertionResult(
            type=spec.type, passed=False, message=f"assertion raised {type(exc).__name__}: {exc}"
        )
    if isinstance(outcome, AssertionResult):
        return outcome
    if isinstance(outcome, bool):
        return AssertionResult(
            type=spec.type, passed=outcome, message="" if outcome else "custom assertion failed"
        )
    return AssertionResult(
        type=spec.type,
        passed=False,
        message=f"assertion returned {type(outcome).__name__}; expected AssertionResult or bool",
    )
