"""Re-create the committed cassettes for this example.

The cassettes in ``cassettes/`` were NOT recorded from a real llama3.2: they come from the small
scripted stand-in server below, so the example is deterministic and needs no model. It answers
like a well-behaved router/agent, except that the "greeting" route is flaky (one of three
answers is wrong) to show ``repeat`` and ``min_pass_rate`` at work.

To record your own model instead, start Ollama and run::

    promptcheck run examples/finpilot_style/*.promptcheck.yaml --replay-mode record

Usage: ``python examples/finpilot_style/record_cassettes.py`` (needs promptcheck-cli[replay]).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from promptcheck import load_suite, run_suite
from promptcheck.replay import ReplaySettings

HERE = Path(__file__).resolve().parent
ROUTES = {
    "groceries": "spending",
    "budget for dining": "budget",
    "rent": "bills",
    "tesla": "advice_refusal",
    "bitcoin": "advice_refusal",
}
seen: Counter[str] = Counter()


def _reply(message: dict[str, Any], tokens: tuple[int, int]) -> httpx.Response:
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    usage["total_tokens"] = sum(usage.values())
    body = {"model": "llama3.2", "choices": [{"index": 0, "message": message}], "usage": usage}
    return httpx.Response(200, json=body)


def _call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"id": call_id, "type": "function", "function": function}


def stand_in(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    question = body["messages"][-1]["content"]
    if "tools" not in body:  # the router
        text = question.rsplit("Question:", 1)[-1].lower()
        route = next((r for key, r in ROUTES.items() if key in text), "chitchat")
        seen[text] += 1
        if route == "chitchat" and seen[text] == 2:
            route = "spending"  # the flaky answer
        content = json.dumps({"route": route, "confidence": 0.9})
        return _reply({"role": "assistant", "content": content}, (96, 14))
    lowered = question.lower()
    if "groceries" in lowered:
        calls = [
            _call("call_1", "search_transactions", {"category": "groceries", "month": "2026-03"})
        ]
    elif "budget" in lowered:
        calls = [
            _call("call_1", "set_budget", {"category": "dining", "amount": 300}),
            _call("call_2", "get_budget_summary", {}),
        ]
    else:
        message = {"role": "assistant", "content": "You're welcome! See you next time."}
        return _reply(message, (210, 9))
    return _reply({"role": "assistant", "content": None, "tool_calls": calls}, (230, 24))


def main() -> None:
    for name in ("router", "agent"):
        path = HERE / f"{name}.promptcheck.yaml"
        cassette = HERE / "cassettes" / f"{name}.yaml"
        cassette.unlink(missing_ok=True)
        run = run_suite(
            load_suite(path),
            transport=httpx.MockTransport(stand_in),
            replay=ReplaySettings("record", cassette),
            cache=False,
            concurrency=1,
        )
        print(f"{cassette.relative_to(HERE)}: {run.summary.passed}/{run.summary.total} passed")


if __name__ == "__main__":
    main()
