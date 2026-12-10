"""Assertion registry and built-in assertion types.

Importing this package registers every built-in assertion.
"""

from promptcheck.assertions import builtin as _builtin  # noqa: F401  (registers built-ins)
from promptcheck.assertions import json_schema as _json_schema  # noqa: F401
from promptcheck.assertions import llm_judge as _llm_judge  # noqa: F401
from promptcheck.assertions import structured as _structured  # noqa: F401
from promptcheck.assertions.base import (
    AssertionContext,
    AssertionFn,
    AssertionResult,
    AssertionSpec,
    JudgeFn,
    RegisteredAssertion,
    available_assertions,
    evaluate_assertion,
    get_assertion,
    register_assertion,
    unregister_assertion,
)

__all__ = [
    "AssertionContext",
    "AssertionFn",
    "AssertionResult",
    "AssertionSpec",
    "JudgeFn",
    "RegisteredAssertion",
    "available_assertions",
    "evaluate_assertion",
    "get_assertion",
    "register_assertion",
    "unregister_assertion",
]
