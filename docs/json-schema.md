# JSON report schema

`promptcheck run --output json` and `promptcheck diff --output json` produce JSON documents with a
stable shape. Every document starts with the same three fields:

| Field                 | Type    | Meaning                                                    |
| --------------------- | ------- | ---------------------------------------------------------- |
| `schema_version`      | integer | Currently `1`. Bumped only for breaking changes.          |
| `kind`                | string  | `"promptcheck.run"` or `"promptcheck.diff"`.               |
| `promptcheck_version` | string  | The version of promptcheck that wrote the file.           |

Within a schema version, fields are only ever **added**, never renamed or removed, so consumers
should ignore keys they do not know.

## `promptcheck.run`

```jsonc
{
  "schema_version": 1,
  "kind": "promptcheck.run",
  "promptcheck_version": "0.2.0",
  "suite": "support.promptcheck.yaml",    // suite file name; comma-separated for several suites
  "started_at": "2026-12-08T10:00:00Z",   // ISO-8601, UTC
  "duration_ms": 1234.5,
  "prompts": ["v1", "v2"],                // prompt names that ran, in order
  "providers": ["ollama"],                // provider ids that ran, in order
  "results": [                            // one per prompt × provider × test
    {
      "prompt": "v1",
      "provider": "ollama",
      "test_index": 0,                    // position in the suite's `tests` list
      "description": "refund request",
      "vars": {"message": "I want my money back"},
      "rendered_prompt": "Classify: I want my money back",  // the user message sent
      "output": "billing",                // null when the request failed
      "latency_ms": 412.7,                // null when the request failed
      "cached": false,                    // true when served from .promptcheck/cache
      "error": null,                      // string when the request or rendering failed
      "assertions": [
        {"type": "equals", "passed": true, "message": "", "score": null}
      ],
      "passed": true                      // no error and every assertion passed
    }
  ],
  "summary": {
    "total": 1, "passed": 1, "failed": 0, "errors": 0,
    "pass_rate": 1.0                      // passed / total, 0.0 when total is 0
  },
  "prompt_metadata": {"v1": {}},          // since 0.2.0, see below
  "metrics": { ... }                      // since 0.2.0, see below
}
```

`score` is set by assertions that grade on a scale, such as `llm_judge` (1–5).

### Added in 0.2.0

All additions are new keys; `schema_version` stays `1`. Optional per-case keys are **left out while
they hold their default value**, so reports of suites that do not use a feature look exactly like
0.1.0 reports.

Per result (when used):

| Key             | Type | Meaning |
| --------------- | ---- | ------- |
| `suite`         | string | Suite file name, set when several suites ran together. |
| `tags`          | list of strings | The case's tags. |
| `expected`      | any | The case's `expected` value. |
| `tool_calls`    | list | `{"id", "name", "arguments": {...}, "raw_arguments": "<json text>"}` per call. |
| `usage`         | object | `{"prompt_tokens", "completion_tokens", "total_tokens"}`; summed over attempts for repeated cases. |
| `cost_usd`      | number | Cost reported by the provider (LiteLLM), summed over attempts. |
| `attempts`      | list | Repeated cases only: one `{"output", "latency_ms", "cached", "error", "assertions", "tool_calls", "usage", "cost_usd", "passed"}` per attempt. The case's own `output`/`assertions` are those of the first failing attempt (or the first attempt). |
| `pass_rate`     | number | Repeated cases only: share of attempts that passed. |
| `min_pass_rate` | number | When not 1.0: the share of attempts a repeated case needs to pass. |

For a repeated case `passed` means `pass_rate ≥ min_pass_rate` (and no error); a case is an
error only if every attempt errored.

Top level:

```jsonc
{
  "prompt_metadata": {                    // per prompt: `metadata` merged over file front matter
    "router": {"version": 3, "owner": "routing-team"}
  },
  "metrics": {
    "total": 9, "passed": 9, "pass_rate": 1.0,
    "latency_p50_ms": 412.0, "latency_p95_ms": 980.5,   // nearest-rank, over every attempt; null if none
    "per_tag": {"safety": {"total": 2, "passed": 2, "pass_rate": 1.0}},
    "assertions": {                        // per assertion type, over every attempt
      "llm_judge": {"count": 6, "passed": 5, "pass_rate": 0.8333, "mean_score": 4.1667, "min_score": 3.0}
    },
    "groups": [                            // one per suite × prompt × provider
      {"suite": "", "prompt": "router", "provider": "ollama", "total": 6, "passed": 6,
       "pass_rate": 1.0, "latency_p50_ms": 410.0, "latency_p95_ms": 980.5,
       "per_tag": {...}, "assertions": {...}}
    ],
    "tokens": {"prompt_tokens": 1800, "completion_tokens": 240, "total_tokens": 2040},
    "cost_usd": null,                      // sum of reported costs; null when none reported
    "cached": 0                            // cases served from the response cache
  },
  "thresholds": [                          // only when the suite sets thresholds / --min-pass-rate
    {"name": "per_tag.safety", "group": "router × ollama", "actual": 1.0, "required": 1.0, "passed": true}
  ],
  "baseline": {                            // only with --baseline
    "baseline": "baseline.json", "max_drop": 0.05,
    "deltas": [
      {"metric": "pass_rate", "group": "overall", "before": 1.0, "after": 0.9, "delta": -0.1,
       "allowed_drop": 0.05, "regressed": true}
    ]
  }
}
```

Threshold `name`s are `pass_rate`, `per_tag.<tag>`, `assertions.<type>.pass_rate|mean_score|min_score`
and `latency_p95_ms` (which passes when `actual ≤ required`; the others when `actual ≥ required`).
A group label is `"<prompt> × <provider>"`, prefixed with `"<suite>: "` when several suites ran.
Baseline metrics are `pass_rate` (overall and per group), `per_tag.<tag>`,
`assertions.<type>.pass_rate` and `assertions.<type>.mean_score`; `allowed_drop` is `max_drop`,
or `max_drop × 5` for 1–5 scores. When `thresholds` is present it decides the run's outcome;
otherwise every case must pass. A baseline regression always fails the run.

## `promptcheck.diff`

```jsonc
{
  "schema_version": 1,
  "kind": "promptcheck.diff",
  "promptcheck_version": "0.1.0",
  "suite": "support.promptcheck.yaml",
  "base": "v1",
  "candidate": "v2",
  "entries": [                            // one per provider × test
    {
      "provider": "ollama",
      "test_index": 3,
      "description": "angry customer",
      "change": "regression",             // regression | fix | still_passing | still_failing
      "base_status": "pass",              // pass | fail | error
      "candidate_status": "fail",
      "base_output": "billing",
      "candidate_output": "Billing department",
      "base_failures": [],
      "candidate_failures": ["equals: expected 'billing', got 'Billing department'"]
    }
  ],
  "summary": {
    "total": 1, "regressions": 1, "fixes": 0, "still_passing": 0, "still_failing": 0,
    "base_pass_rate": 1.0, "candidate_pass_rate": 0.0
  }
}
```
