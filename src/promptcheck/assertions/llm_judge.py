"""``llm_judge``: ask a (configurable) model to grade the output against a rubric."""

from __future__ import annotations

import json
import re
from typing import Any

from promptcheck.assertions.base import (
    AssertionContext,
    AssertionResult,
    AssertionSpec,
    register_assertion,
)
from promptcheck.errors import PromptcheckError

JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator of AI assistant responses. "
    "You grade only against the rubric you are given."
)

JUDGE_TEMPLATE = """\
Grade the RESPONSE against the RUBRIC.

<rubric>
{rubric}
</rubric>

<prompt>
{prompt}
</prompt>

<response>
{output}
</response>

Score 1-5: 1 = does not meet the rubric at all, 3 = partially meets it, 5 = fully meets it.
Reply with only a JSON object: {{"score": <integer 1-5>, "reason": "<one short sentence>"}}"""

_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_SCORE_RE = re.compile(r"score\W{0,5}([1-5](?:\.\d+)?)", re.IGNORECASE)


def _rubric(spec: AssertionSpec) -> Any:
    return spec.option("rubric") if spec.option("rubric") is not None else spec.value


def _validate(spec: AssertionSpec) -> None:
    rubric = _rubric(spec)
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError("'llm_judge' needs a rubric: set 'value' (or 'rubric') to a string")
    if spec.threshold is not None and not 1 <= spec.threshold <= 5:
        raise ValueError("'llm_judge' threshold must be between 1 and 5")
    provider = spec.option("provider")
    if provider is not None and (not isinstance(provider, str) or not provider):
        raise ValueError("'llm_judge' provider must be a provider id")


def build_judge_messages(rubric: str, prompt: str, output: str) -> list[dict[str, str]]:
    """The chat messages sent to the judge model."""
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": JUDGE_TEMPLATE.format(rubric=rubric.strip(), prompt=prompt, output=output),
        },
    ]


def parse_verdict(text: str) -> tuple[float, str]:
    """Extract ``(score, reason)`` from a judge reply.

    Accepts a JSON object anywhere in the text, falling back to a ``score: N`` pattern.

    Raises:
        ValueError: if no score between 1 and 5 can be found.
    """
    score: float | None = None
    reason = ""
    match = _OBJECT_RE.search(text)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and isinstance(data.get("score"), (int, float, str)):
            try:
                score = float(data["score"])
            except ValueError:
                score = None
            reason = str(data.get("reason", "")).strip()
    if score is None:
        fallback = _SCORE_RE.search(text)
        if fallback:
            score = float(fallback.group(1))
            reason = reason or text.strip()[:200]
    if score is None or not 1 <= score <= 5:
        raise ValueError(f"judge reply has no score between 1 and 5: {text.strip()[:200]!r}")
    return score, reason


@register_assertion("llm_judge", validator=_validate)
async def llm_judge(output: str, spec: AssertionSpec, ctx: AssertionContext) -> AssertionResult:
    """A judge model scores the output 1-5 against a rubric; passes if score >= threshold."""
    if ctx.judge is None:
        return AssertionResult(type=spec.type, passed=False, message="no judge provider available")
    threshold = spec.threshold if spec.threshold is not None else ctx.judge_threshold
    messages = build_judge_messages(str(_rubric(spec)), ctx.prompt, output)
    try:
        reply = await ctx.judge(spec.option("provider"), messages)
    except PromptcheckError as exc:
        return AssertionResult(type=spec.type, passed=False, message=f"judge request failed: {exc}")
    try:
        score, reason = parse_verdict(reply)
    except ValueError as exc:
        return AssertionResult(type=spec.type, passed=False, message=str(exc))
    passed = score >= threshold
    verdict = f"score {score:g}/5 (threshold {threshold:g})"
    return AssertionResult(
        type=spec.type,
        passed=passed,
        score=score,
        message=f"{verdict}: {reason}" if reason else verdict,
    )
