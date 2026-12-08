# promptcheck

[![CI](https://github.com/chetan1804/promptcheck-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/chetan1804/promptcheck-cli/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/promptcheck-cli.svg)](https://pypi.org/project/promptcheck-cli/)
[![Python](https://img.shields.io/pypi/pyversions/promptcheck-cli.svg)](https://pypi.org/project/promptcheck-cli/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-mypy%20strict-informational.svg)](https://mypy-lang.org/)

**pytest-style regression testing for LLM prompts.** Write test cases in YAML, run them against any
OpenAI-compatible model (including free, local [Ollama](https://ollama.com)), and see exactly what
improved or broke between prompt versions.

```text
$ promptcheck diff spam.promptcheck.yaml --base v1 --candidate v2
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━┳━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Provider ┃ Test               ┃ Change      ┃  v1  ┃  v2  ┃ Details                            ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━╇━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ ollama   │ legitimate invoice │ REGRESSION  │ PASS │ FAIL │ equals: expected 'ham', got 'spam' │
│ ollama   │ bank phishing      │ FIXED       │ FAIL │ PASS │ fixed equals: expected 'spam', ... │
│ ollama   │ promo offer        │ FIXED       │ FAIL │ PASS │ fixed equals: expected 'spam', ... │
│ ollama   │ prize scam         │ pass → pass │ PASS │ PASS │                                    │
└──────────┴────────────────────┴─────────────┴──────┴──────┴────────────────────────────────────┘
1 regression(s), 2 fix(es), 1 still passing, 0 still failing · pass rate 50% → 75%
```

- **Zero cost by default.** Targets local Ollama out of the box; a built-in `mock` provider runs
  suites offline in CI.
- **Assertions you already understand:** `contains`, `regex`, `equals`, `json_schema`,
  `latency_ms_max`, rubric-based `llm_judge`, and your own in Python via `@register_assertion`.
- **Prompt diffs:** compare two prompt versions test by test. Regressions fail the build.
- **Fast reruns:** async, concurrency-limited runs with retries and a local response cache.
- **Reports:** terminal table, stable JSON, and a single-file HTML report
  ([sample](docs/sample-report.html)).
- **pytest native:** `*.promptcheck.yaml` files are collected as pytest tests.

> Install from PyPI as **`promptcheck-cli`**. You still run the `promptcheck` command and write
> `import promptcheck` in Python.

## Contents

- [30-second quickstart](#30-second-quickstart)
- [Writing a suite](#writing-a-suite)
- [Assertions](#assertions)
- [CLI reference](#cli-reference)
- [pytest plugin](#pytest-plugin)
- [Python API](#python-api)
- [Using promptcheck in CI](#using-promptcheck-in-ci)
- [How it compares](#how-it-compares)
- [Roadmap](#roadmap)
- [Contributing](#contributing)

## 30-second quickstart

```bash
pip install promptcheck-cli      # or: uv tool install promptcheck-cli

promptcheck init                 # writes example.promptcheck.yaml + prompts/
promptcheck run example.promptcheck.yaml --provider mock     # offline, instant
```

Now point it at a real model, for free:

```bash
ollama pull llama3.2             # https://ollama.com
promptcheck run example.promptcheck.yaml --provider ollama
promptcheck diff example.promptcheck.yaml --base v1 --candidate v2 --provider ollama
promptcheck run example.promptcheck.yaml --output html      # → promptcheck-report.html
```

More in [`examples/`](examples/): a support-ticket classifier, JSON extraction with a schema and an
LLM judge, and a prompt v1 → v2 diff.

## Writing a suite

A suite is a YAML file with **prompts** (what you are testing), **providers** (which models), and
**tests** (inputs and expectations). Every prompt runs against every provider for every test.

```yaml
description: Support ticket classifier

prompts:                               # mapping form: name → template, or name → options
  v1: "Classify this support message as billing, technical or other: {{message}}"
  v2:
    system: You are a precise support triage assistant. Reply with one lowercase word.
    file: prompts/classify_v2.txt      # paths are relative to this YAML file

providers:
  - id: ollama
    type: openai_compat
    base_url: http://localhost:11434/v1
    model: llama3.2
    temperature: 0
  - id: openai                          # any OpenAI-compatible endpoint works
    type: openai_compat
    base_url: https://api.openai.com/v1
    model: gpt-4o-mini
    api_key_env: OPENAI_API_KEY        # name of the env var holding the key

defaults:                              # merged into every test
  assert:
    - type: max_length
      value: 20

tests:
  - description: double charge
    vars:
      message: I was charged twice this month.
    assert:
      - type: equals
        value: billing
```

### Reference

**Top level**

| Key           | Type            | Default                  | Description |
| ------------- | --------------- | ------------------------ | ----------- |
| `description` | string          | –                        | Shown in reports. |
| `prompts`     | list or mapping | **required**             | Named prompt templates (see below). |
| `providers`   | list            | local Ollama `llama3.2`  | Models to run against. |
| `tests`       | list            | **required**             | Test cases. |
| `defaults`    | mapping         | –                        | `vars` and `assert` applied to every test (test values win). |
| `judge`       | mapping         | –                        | `provider` (id) and `threshold` (1–5, default `4`) for `llm_judge`. |
| `plugins`     | list            | –                        | Python modules or `.py` files (relative to the suite) that register custom assertions. |

**`prompts`**: either a mapping `name: "template"` / `name: {template|file, system}`, or a list of
`{name, template|file, system}`.

| Key        | Description |
| ---------- | ----------- |
| `name`     | Unique prompt name, used by `--prompt`, `--base` and `--candidate`. |
| `template` | Inline template. `{{var}}` placeholders are filled from the test's `vars`. |
| `file`     | Load the template from a file instead (relative to the suite). |
| `system`   | Optional system message template. |

Templates are [Jinja2](https://jinja.palletsprojects.com/) with strict undefined variables, so
filters such as `{{ items | join(", ") }}` work and a missing variable is reported as an error.

**`providers`**

| Key                | Default                       | Description |
| ------------------ | ----------------------------- | ----------- |
| `id`               | **required**                  | Unique id, used by `--provider`. |
| `type`             | `openai_compat`               | `openai_compat` or `mock`. |
| `base_url`         | `http://localhost:11434/v1`   | Server URL; promptcheck calls `{base_url}/chat/completions`. |
| `model`            | required for `openai_compat`  | Model name, e.g. `llama3.2`. |
| `api_key_env`      | –                             | Environment variable that holds the API key (sent as a Bearer token). |
| `temperature`      | `0`                           | Sampling temperature (`null` to leave it to the server). |
| `max_tokens`       | –                             | Maximum tokens to generate. |
| `timeout`          | `60`                          | Request timeout in seconds. |
| `headers`          | –                             | Extra HTTP headers. |
| `responses`        | –                             | *mock only:* list of `{match: <regex>, output: <text>, ignore_case: true}` rules. |
| `default_response` | –                             | *mock only:* reply when no rule matches (otherwise the prompt is echoed). |
| `latency_ms`       | `0`                           | *mock only:* simulated latency. |

The `mock` provider tries its rules in order against the full prompt text (system + user) and replies
with the first match. That makes suites runnable in CI without any model.

**`tests`**

| Key           | Description |
| ------------- | ----------- |
| `description` | Human-readable name (defaults to `test #N`). |
| `vars`        | Variables for the prompt template. |
| `assert`      | List of assertions; each has a `type`, usually a `value`, and type-specific options. |

Mistakes are reported with the exact field and line:

```text
$ promptcheck validate suite.yaml
error: Invalid suite suite.yaml (2 problems):
  - tests[1].assert[0].type (line 18): unknown assertion type 'containz' (known: contains, equals, …)
  - providers[0] (line 4): 'model' is required for openai_compat providers
```

## Assertions

| Type             | `value`                              | Passes when |
| ---------------- | ------------------------------------ | ----------- |
| `contains`       | string or list of strings            | output contains every string (case-sensitive) |
| `icontains`      | string or list of strings            | output contains every string (case-insensitive) |
| `not_contains`   | string or list of strings            | output contains none of the strings (case-sensitive) |
| `equals`         | string                               | output equals `value`, ignoring surrounding whitespace (`strip: false` to compare exactly) |
| `starts_with`    | string                               | output (leading whitespace removed) starts with `value` |
| `regex`          | regular expression                   | `re.search` finds a match (`ignore_case: true` supported) |
| `json_valid`     | –                                    | output parses as JSON (a surrounding Markdown code fence is ignored) |
| `json_schema`    | JSON Schema (YAML mapping or JSON string) | output is JSON that validates against the schema |
| `min_length`     | integer                              | stripped output has at least `value` characters |
| `max_length`     | integer                              | stripped output has at most `value` characters |
| `latency_ms_max` | number                               | response arrived within `value` ms (cached results keep their original latency) |
| `llm_judge`      | rubric text (or `rubric:`)           | a judge model scores the output 1–5 against the rubric and the score ≥ `threshold` |

### `llm_judge`

```yaml
judge:
  provider: ollama        # default judge; falls back to the first provider
  threshold: 4            # default pass mark (1–5)

tests:
  - vars: {question: "How do I reset my password?"}
    assert:
      - type: llm_judge
        value: The answer gives concrete steps and does not invent features.
        threshold: 3       # optional per-assertion override
        provider: ollama   # optional per-assertion judge
```

The judge gets the rubric, the rendered prompt and the output, and must reply with
`{"score": 1-5, "reason": "..."}`. Score and reason are shown in every report. Judge calls use the
same cache, retries and concurrency limit as everything else.

### Custom assertions

```python
# checks.py
from promptcheck import AssertionResult, register_assertion


@register_assertion("word_count_max")
def word_count_max(output, spec, ctx):
    """At most `value` words."""
    words = len(output.split())
    return AssertionResult(
        type=spec.type,
        passed=words <= int(spec.value),
        message=f"{words} words",
    )
```

```yaml
plugins: [checks.py]
tests:
  - vars: {topic: tides}
    assert:
      - {type: word_count_max, value: 50}
```

An assertion receives the output, its spec (`spec.value`, `spec.option("any_key")`) and a context
(`ctx.vars`, `ctx.prompt`, `ctx.latency_ms`, `ctx.provider_id`, `ctx.judge`). It may return a `bool`
or an `AssertionResult`, and may be `async`. Pass `validator=` to `@register_assertion` to reject bad
configuration at load time.

## CLI reference

```text
promptcheck init [DIR] [--force]
promptcheck validate SUITE
promptcheck run SUITE [--provider ID]... [--prompt NAME]... [--output table|json|html]
                      [--out FILE] [--concurrency N] [--no-cache]
promptcheck diff SUITE --base PROMPT_A --candidate PROMPT_B [--provider ID]...
                      [--output table|json] [--out FILE] [--changes-only]
                      [--concurrency N] [--no-cache]
promptcheck --version
```

| Command    | What it does | Exit code |
| ---------- | ------------ | --------- |
| `init`     | Writes `example.promptcheck.yaml` and `prompts/sentiment_v1.txt`. | 0, or 1 if files exist (use `--force`) |
| `validate` | Loads and checks a suite without calling any model. | 0 valid, 2 invalid |
| `run`      | Runs every prompt × provider × test. | 0 all passed, 1 any failure/error, 2 config error |
| `diff`     | Runs two prompts and classifies each test as regression, fix, still passing or still failing. | 0 no regressions, 1 any regression, 2 config error |

Output options:

- `--output table` (default) prints a table; `--out FILE` also saves it as plain text.
- `--output json` prints the [JSON report](docs/json-schema.md) to stdout, or to `--out FILE`.
- `--output html` writes a self-contained report to `--out` (default `promptcheck-report.html`).

Responses from `openai_compat` providers are cached in `./.promptcheck/cache`, keyed by a sha256 of
the provider, model, messages and sampling settings, so unchanged tests rerun instantly. Use
`--no-cache` to bypass it, or delete the folder to clear it.

## pytest plugin

Installing promptcheck registers a pytest plugin. Any file named `*.promptcheck.yaml` is collected,
and each prompt × provider × test becomes its own pytest item:

```text
$ pytest tests/prompts -v --promptcheck-provider ollama
tests/prompts/support.promptcheck.yaml::double charge[v1-ollama] PASSED
tests/prompts/support.promptcheck.yaml::double charge[v2-ollama] FAILED
...
promptcheck case failed: double charge [v2 / ollama]
  vars: message='I was charged twice this month.'
  prompt:
      Classify this support message as billing, technical or other: I was charged twice this month.
  output:
      Billing.
  assertions:
    PASS max_length
    FAIL equals: expected 'billing', got 'Billing.'
```

Options: `--promptcheck-provider ID`, `--promptcheck-prompt NAME` (both repeatable) and
`--promptcheck-no-cache`. `-k`, `-x`, `--lf` and `--junitxml` work as usual; the model output is
attached to each junit test case as an `output` property.

## Python API

```python
from promptcheck import load_suite, run_suite

suite = load_suite("support.promptcheck.yaml")
result = run_suite(suite, providers=["ollama"], concurrency=8)

print(result.summary.pass_rate)
for case in result.results:
    if not case.passed:
        print(case.description, case.output, [a.message for a in case.failures])
```

Also available: `run_suite_async`, `parse_suite` (YAML text), `promptcheck.diff.compute_diff`, and
the renderers in `promptcheck.report` (`render_json`, `render_html`, `render_table`).

## Using promptcheck in CI

Run the offline `mock` provider on every pull request, and a real model where you have one:

```yaml
# .github/workflows/prompts.yml
name: Prompt regression tests
on: [pull_request]

jobs:
  prompts:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: astral-sh/setup-uv@v6
      - run: uv tool install promptcheck-cli

      - name: Validate suites
        run: promptcheck validate prompts/support.promptcheck.yaml

      - name: Prompt v2 must not regress against v1 (offline mock)
        run: promptcheck diff prompts/support.promptcheck.yaml --base v1 --candidate v2 -p mock

      # Optional: a real model on the runner, still free
      - name: Start Ollama
        run: |
          curl -fsSL https://ollama.com/install.sh | sh
          ollama serve & sleep 5
          ollama pull llama3.2
      - name: Run suite against llama3.2
        run: promptcheck run prompts/support.promptcheck.yaml -p ollama --output html --out report.html
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: promptcheck-report
          path: report.html
```

The non-zero exit codes on failures and regressions are what make this a merge gate.

## How it compares

| | promptcheck | [promptfoo](https://github.com/promptfoo/promptfoo) | [DeepEval](https://github.com/confident-ai/deepeval) | Manual checking |
| --- | --- | --- | --- | --- |
| Language / install | Python, `pip install promptcheck-cli` | Node.js, `npx` | Python, `pip install` | – |
| Test format | YAML (+ Python plugins) | YAML / JS | Python test code | Spreadsheet / chat |
| Runs free and offline | ✅ Ollama default + `mock` provider | ✅ supports local models | ⚠️ most metrics need an LLM judge (OpenAI by default) | ✅ but slow |
| Deterministic assertions | ✅ | ✅ (many more) | some | – |
| LLM-as-judge | ✅ `llm_judge` rubric | ✅ | ✅ (many research metrics) | you are the judge |
| Prompt A vs B diff with regressions | ✅ `promptcheck diff`, exits 1 | side-by-side matrix view | via its hosted platform | by eye |
| pytest integration | ✅ native YAML collection | – | ✅ | – |
| Red teaming / RAG metrics | ❌ (not a goal) | ✅ | ✅ | – |
| Scope | small, focused, easy to read | broad platform | broad framework + cloud | – |

**Pick promptcheck** when you want a small, Python-native tool that treats prompts like code: YAML
test cases, a pass/fail exit code, a diff between prompt versions and a free local model. **Pick
promptfoo or DeepEval** when you need red teaming, RAG metrics, dataset management or a hosted
dashboard.

## Roadmap

- More providers: native Anthropic and Gemini APIs, Ollama's native API
- `similar` assertion (embedding similarity) using local embedding models
- Repeat runs (`repeat: N`) with pass-rate thresholds for non-deterministic outputs
- Token usage and cost columns in reports
- HTML diff report and a GitHub PR comment summary
- `promptcheck watch` to rerun on prompt file changes
- Dataset-driven tests from CSV/JSONL files

Ideas and votes are welcome in [issues](https://github.com/chetan1804/promptcheck-cli/issues).

## Contributing

Contributions are very welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). In short:

```bash
uv sync
uv run ruff check . && uv run mypy src && uv run coverage run -m pytest && uv run coverage report
```

Tests never call a real model, so the whole suite runs offline in a few seconds.

## License

[MIT](LICENSE) © Chetan Prakash Shinde ([@chetan1804](https://github.com/chetan1804))
