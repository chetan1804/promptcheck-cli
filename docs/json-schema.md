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
  "promptcheck_version": "0.1.0",
  "suite": "support.promptcheck.yaml",    // suite file name (or description)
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
  }
}
```

`score` is set by assertions that grade on a scale, such as `llm_judge` (1–5).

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
