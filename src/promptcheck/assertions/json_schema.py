"""``json_schema``: validate JSON output against a JSON Schema."""

from __future__ import annotations

import json
from typing import Any

import jsonschema
from jsonschema.exceptions import SchemaError

from promptcheck.assertions.base import (
    AssertionContext,
    AssertionResult,
    AssertionSpec,
    register_assertion,
)
from promptcheck.assertions.builtin import extract_json_text


def _schema(spec: AssertionSpec) -> dict[str, Any]:
    value = spec.value
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("'json_schema' needs 'value' to be a JSON Schema object")
    return value


def _validate(spec: AssertionSpec) -> None:
    try:
        schema = _schema(spec)
    except json.JSONDecodeError as exc:
        raise ValueError(f"'json_schema' value is not valid JSON: {exc}") from None
    try:
        jsonschema.validators.validator_for(schema).check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"'json_schema' value is not a valid JSON Schema: {exc.message}") from None


@register_assertion("json_schema", validator=_validate)
def json_schema(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """Output is JSON that validates against the schema in ``value`` (YAML mapping or JSON text)."""
    try:
        document = json.loads(extract_json_text(output))
    except json.JSONDecodeError as exc:
        return AssertionResult(type=spec.type, passed=False, message=f"invalid JSON: {exc}")
    schema = _schema(spec)
    validator = jsonschema.validators.validator_for(schema)(schema)
    errors = sorted(validator.iter_errors(document), key=lambda e: list(e.absolute_path))
    if not errors:
        return AssertionResult(type=spec.type, passed=True)
    details = []
    for error in errors[:3]:
        where = "/".join(str(p) for p in error.absolute_path) or "<root>"
        details.append(f"{where}: {error.message}")
    more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
    return AssertionResult(
        type=spec.type, passed=False, message="schema violations: " + "; ".join(details) + more
    )
