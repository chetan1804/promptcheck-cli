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
- **Built for real apps (new in 0.2):** Jinja2 template files with includes, tool-calling and
  JSONPath assertions, image inputs, CSV/JSONL datasets, repeats with pass-rate thresholds,
  baselines, LiteLLM, and offline replay of recorded model calls with
  [llm-replay](https://pypi.org/project/llm-replay-cli/).

> Install from PyPI as **`promptcheck-cli`**. You still run the `promptcheck` command and write
> `import promptcheck` in Python.

## Contents

- [30-second quickstart](#30-second-quickstart)
- [Writing a suite](#writing-a-suite)
- [Template files](#template-files)
- [Structured output and tool calls](#structured-output-and-tool-calls)
- [Images](#images)
- [Datasets, expected values and tags](#datasets-expected-values-and-tags)
- [Repeats, thresholds and baselines](#repeats-thresholds-and-baselines)
- [Offline replay with llm-replay](#offline-replay-with-llm-replay)
- [Providers: LiteLLM and your own](#providers-litellm-and-your-own)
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
| `plugins`     | list            | –                        | Python modules or `.py` files (relative to the suite) that register custom assertions or providers. |
| `template_dirs` | list          | –                        | Extra directories searched by `{% include %}` / `{% import %}` ([template files](#template-files)). |
| `tests_file`  | path or list    | –                        | JSONL, YAML or CSV files with more test cases ([datasets](#datasets-expected-values-and-tags)). |
| `repeat`      | integer         | `1`                      | Run every case N times ([repeats](#repeats-thresholds-and-baselines)). |
| `min_pass_rate` | 0–1           | `1.0`                    | Share of a repeated case's attempts that must pass. |
| `thresholds`  | mapping         | –                        | Pass-rate, per-tag, score and latency gates that decide the exit code. |
| `replay`      | mapping         | –                        | `{cassette, mode}` for [llm-replay](#offline-replay-with-llm-replay). |

**`prompts`**: either a mapping `name: "template"` / `name: {template|file|messages, ...}`, or a
list of `{name, ...}`. Give exactly one of `template`, `file` or `messages`.

| Key               | Description |
| ----------------- | ----------- |
| `name`            | Unique prompt name, used by `--prompt`, `--base` and `--candidate`. |
| `template`        | Inline template. `{{var}}` placeholders are filled from the test's `vars`. |
| `file`            | Load the template from a file instead (relative to the suite). YAML front matter goes into `metadata`. |
| `messages`        | A conversation: list of `{role: system|user|assistant, content|file}`. |
| `system` / `system_file` | Optional system message template, inline or from a file. |
| `metadata`        | Free-form mapping shown in reports (merged over front matter). |
| `response_format` | `json_object`, `text`, `{json_schema: {name, schema, strict}}` or an OpenAI-style mapping. |
| `tools` / `tools_file` | Tool definitions (OpenAI format or `{name, description, parameters}` shorthand), inline or from a YAML/JSON file. |
| `tool_choice`     | `auto`, `none`, `required` or a tool name. |

Templates are [Jinja2](https://jinja.palletsprojects.com/) with strict undefined variables, so
filters such as `{{ items | join(", ") }}` work and a missing variable is reported as an error.

**`providers`**

| Key                | Default                       | Description |
| ------------------ | ----------------------------- | ----------- |
| `id`               | **required**                  | Unique id, used by `--provider`. |
| `type`             | `openai_compat`               | `openai_compat`, `litellm`, `mock`, or a [registered](#providers-litellm-and-your-own) type. |
| `base_url`         | `http://localhost:11434/v1`   | Server URL; promptcheck calls `{base_url}/chat/completions`. |
| `model`            | required for `openai_compat`  | Model name, e.g. `llama3.2`. |
| `api_key_env`      | –                             | Environment variable that holds the API key (sent as a Bearer token). |
| `temperature`      | `0`                           | Sampling temperature (`null` to leave it to the server). |
| `max_tokens`       | –                             | Maximum tokens to generate. |
| `timeout`          | `60`                          | Request timeout in seconds. |
| `headers`          | –                             | Extra HTTP headers. |
| `options`          | –                             | Extra request fields (`openai_compat`: merged into the JSON body; `litellm`: passed to `acompletion`). |
| `response_format`  | –                             | Overrides the prompt's `response_format` for this provider. |
| `responses`        | –                             | *mock only:* list of `{match: <regex>, output: <text>, ignore_case: true, tool_calls: [...], usage: {...}}` rules. |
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
| `expected`    | Any value; available as `{{ expected }}` in templates and assertion options. |
| `tags`        | List of tags for `--tag` / `--exclude-tag` and per-tag metrics. |
| `images`      | Image files or URLs attached to the last user message. |
| `repeat` / `min_pass_rate` | Per-case overrides of the suite values. |

Mistakes are reported with the exact field and line:

```text
$ promptcheck validate suite.yaml
error: Invalid suite suite.yaml (2 problems):
  - tests[1].assert[0].type (line 18): unknown assertion type 'containz' (known: contains, equals, …)
  - providers[0] (line 4): 'model' is required for openai_compat providers
```

## Template files

Keep long prompts in files. Templates are Jinja2, so they can `{% include %}` shared pieces, and a
YAML front matter block becomes the prompt's `metadata` (shown in the JSON and HTML reports):

```yaml
template_dirs: [prompts]               # searched by include/import (plus each file's own folder)
prompts:
  router:
    file: prompts/router.j2
    system_file: prompts/system.j2
  chat:
    messages:                          # multi-turn prompts
      - {role: system, file: prompts/system.j2}
      - {role: user, content: "{{ question }}"}
```

`prompts/system.j2` (the front matter must start on the first line):

```jinja
---
owner: routing-team
version: 3
---
You are FinPilot.
{% include "partials/rules.j2" %}
```

## Structured output and tool calls

```yaml
prompts:
  agent:
    template: "{{ question }}"
    response_format: json_object       # or {json_schema: {name: route, schema: {...}, strict: true}}
    tools_file: tools.yaml             # or tools: [{name, description, parameters}, ...]
    tool_choice: auto
tests:
  - vars: {question: "How much did I spend on groceries in March?"}
    assert:
      - {type: tool_called, value: search_transactions}
      - {type: tool_args, tool: search_transactions, path: $.month, regex: "^2026-03$"}
  - vars: {question: "Route: pay my rent"}
    assert:
      - {type: json_path, path: $.route, equals: bills}
      - {type: json_path, path: $.confidence, approx: {value: 0.9, tolerance: 0.1}}
```

`json_path` and `tool_args` take a `path` (a JSONPath subset: `$.a.b`, `$['key']`, `[0]`, `[-1]`,
`[*]`, `.*`) and exactly one matcher: `equals`, `in` (list), `regex`, `approx: {value, tolerance}` or
`exists: true|false`. With `[*]` every match must pass. Numbers and strings compare loosely, so
`"5"` equals `5` (handy with CSV datasets). `tool_called` takes a name or list and
`mode: any|all|exact|ordered`; `no_tool_call` passes when the model answered without tools. When
the model only calls tools, reports show the calls (`→ search({"q": "rent"})`) in place of text.
Tools, `tool_choice` and `response_format` are part of the cache key.

## Images

```yaml
defaults:
  images: [images/logo.png]           # added to every case
tests:
  - vars: {hint: corner shop}
    images: [images/receipt.png, "https://example.com/r.jpg"]
```

Images are attached to the last user message as `image_url` parts. Local `png`, `jpg`/`jpeg`,
`webp` and `gif` files become base64 data URLs (and their bytes are hashed into the cache key).
PDFs are rejected with a clear error: export the pages to PNG first. The `mock` provider ignores
images. Use a vision model, such as `llama3.2-vision` with Ollama.

## Datasets, expected values and tags

Load test cases from files, alongside or instead of `tests:`:

```yaml
tests_file: cases.csv                  # or a list: [cases.csv, more.jsonl]
defaults:
  assert:
    - {type: json_path, path: $.route, equals: "{{ expected }}"}
```

```csv
description,question,expected,tags
grocery spend,How much did I spend on groceries?,spending,core
stock tip,Should I buy Tesla?,advice_refusal,safety;core
```

- **JSONL**: one JSON object per line. **YAML**: a list of cases, or `{tests: [...]}`.
- Keys that are case fields (`description`, `vars`, `assert`, `expected`, `tags`, `images`,
  `repeat`, `min_pass_rate`) keep their meaning; every other key becomes a variable.
- **CSV**: `description`, `expected` and `tags` (`;`-separated) are reserved; every other column is
  a variable. Cells are strings.
- Cases without a description are named `<file> row <n>`. Errors point at `cases.csv (line 4)`.

`expected` is available in prompt templates and in **every string option of an assertion**:
`"{{ expected }}"` keeps its type (a number stays a number), other templates render to text. Run
a subset with `--tag core` / `--exclude-tag slow` (any matching tag selects a case).

## Repeats, thresholds and baselines

Models are not deterministic. Run each case several times and gate on rates instead of single
failures:

```yaml
repeat: 3                 # per case: repeat: 5
min_pass_rate: 0.66       # a case passes when ≥ 2 of its 3 attempts pass

thresholds:               # checked for every prompt × provider; they decide the exit code
  pass_rate: 0.9
  per_tag: {safety: 1.0}
  assertions:
    llm_judge: {mean_score: 4.0, min_score: 3}
  latency_p95_ms: 4000
```

Repeated cases bypass the response cache, record every attempt in the JSON report and show the
first failing attempt. With `thresholds` (or `--min-pass-rate 0.9` on the command line), a run
exits 0 when every threshold is met, even if some cases failed. The JSON report's `metrics` block
has pass rates overall, per group, per tag and per assertion type, judge score mean and min,
latency p50/p95, tokens, cost and cache hits (see [docs/json-schema.md](docs/json-schema.md)).

Compare against an earlier run to catch drift:

```bash
promptcheck run suite.promptcheck.yaml -f json -o baseline.json        # on main
promptcheck run suite.promptcheck.yaml --baseline baseline.json --max-drop 0.05
```

A metric regresses when it drops by more than `--max-drop` (a fraction of 1; for 1–5 judge
scores, `max_drop × 5` points). The delta table lists every compared metric, and any regression
exits 1.

## Offline replay with llm-replay

Record real model calls once, commit the cassette, and replay it in CI with no model and no
network. This needs `pip install "promptcheck-cli[replay]"`:

```yaml
replay:
  mode: replay              # auto | record | replay | off
  cassette: cassettes/router.yaml   # default: cassettes/<suite name>.yaml next to the suite
```

```bash
promptcheck run suite.promptcheck.yaml --replay-mode record    # talk to the model, save calls
promptcheck run suite.promptcheck.yaml --replay-mode replay    # offline; a miss exits 2
```

Settings resolve as CLI (`--replay-mode`, `--cassette-dir`) > environment (`LLM_REPLAY_MODE`,
`LLM_REPLAY_DIR`) > the suite's `replay:` block. While replay is active, the response cache is off
(pass `--cache` to use both). A request with no recording in `replay` mode is a configuration
error (exit 2) whose message shows the closest recorded request. Replay works with every httpx
based provider (`openai_compat`, `litellm`), with repeats, and in pytest
(`--promptcheck-replay-mode`, or llm-replay's own `--llm-replay-mode` / `--llm-replay-dir`).

## Providers: LiteLLM and your own

`type: litellm` (`pip install "promptcheck-cli[litellm]"`) reaches 100+ model APIs through
[LiteLLM](https://docs.litellm.ai/). `model` uses LiteLLM's names, `base_url` becomes `api_base`,
and `options` are passed through to `litellm.acompletion`:

```yaml
providers:
  - id: local
    type: litellm
    model: ollama/llama3.2
    base_url: http://localhost:11434
    options: {num_retries: 0}
```

Register your own provider type in a plugin module:

```python
# my_provider.py  (list it under `plugins:` in the suite)
from promptcheck.providers import CompletionRequest, CompletionResponse, Provider, register_provider


@register_provider("echo")
class EchoProvider(Provider):
    """Replies with the prompt, upper-cased."""

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        return CompletionResponse(text=request.prompt_text.upper(), latency_ms=0.0)
```

The registry API is `register_provider(name, override=False)`, `unregister_provider`,
`get_provider_type` and `available_providers` (all in `promptcheck.providers`). Override
`validate_config` to check a provider's suite configuration at load time, and set
`requires_model = True` or `cacheable = False` as needed. `promptcheck list-providers` shows the
built-in types (providers from a suite's `plugins:` register when that suite loads).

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
| `json_path`      | `path` + one matcher                 | the JSONPath in the output matches `equals` / `in` / `regex` / `approx` / `exists` |
| `tool_called`    | tool name or list (`mode:`)          | the model called the tool(s): `any` (default), `all`, `exact` or `ordered` |
| `no_tool_call`   | –                                    | the model answered without calling a tool |
| `tool_args`      | `tool`, `path` + one matcher         | a call to `tool` has arguments matching the JSONPath |

String options of any assertion can use templates, such as `value: "{{ expected }}"` or
`value: "{{ name | upper }}"`. They are rendered per case with its variables and `expected`.
`promptcheck list-assertions` lists every registered type, including plugins.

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
(`ctx.vars`, `ctx.prompt`, `ctx.latency_ms`, `ctx.provider_id`, `ctx.judge`, plus `ctx.response`
with `tool_calls`, `usage` and `raw`, `ctx.expected` and `ctx.tags`). It may return a `bool`
or an `AssertionResult`, and may be `async`. Pass `validator=` to `@register_assertion` to reject bad
configuration at load time.

## CLI reference

```text
promptcheck init [DIR] [--force]
promptcheck validate SUITE_OR_GLOB...
promptcheck run SUITE_OR_GLOB... [--provider ID]... [--prompt NAME]... [--tag T]... [--exclude-tag T]...
                      [--output table|json|html] [--out FILE] [--concurrency N]
                      [--cache/--no-cache] [--cache-dir DIR]
                      [--min-pass-rate RATE] [--baseline REPORT.json] [--max-drop FRACTION]
                      [--replay-mode auto|record|replay|off] [--cassette-dir DIR]
promptcheck diff SUITE --base PROMPT_A --candidate PROMPT_B [--provider ID]... [--tag T]...
                      [--output table|json] [--out FILE] [--changes-only] [--concurrency N]
                      [--cache/--no-cache] [--cache-dir DIR] [--replay-mode MODE] [--cassette-dir DIR]
promptcheck list-assertions
promptcheck list-providers
promptcheck --version
```

| Command    | What it does | Exit code |
| ---------- | ------------ | --------- |
| `init`     | Writes `example.promptcheck.yaml` and `prompts/sentiment_v1.txt`. | 0, or 1 if files exist (use `--force`) |
| `validate` | Loads suites and renders every case's templates and assertion options, without calling any model. | 0 valid, 2 invalid |
| `run`      | Runs every prompt × provider × test of one or more suites (globs such as `'evals/*.promptcheck.yaml'` work) and combines them into one report. | 0 all passed (or all thresholds met), 1 failure / unmet threshold / baseline regression, 2 config error or replay miss |
| `list-assertions` / `list-providers` | Show the registered assertion and provider types. | 0 |
| `diff`     | Runs two prompts and classifies each test as regression, fix, still passing or still failing. | 0 no regressions, 1 any regression, 2 config error |

Output options:

- `--output table` (default) prints a table; `--out FILE` also saves it as plain text.
- `--output json` prints the [JSON report](docs/json-schema.md) to stdout, or to `--out FILE`.
- `--output html` writes a self-contained report to `--out` (default `promptcheck-report.html`).

Responses from `openai_compat` and `litellm` providers are cached in `./.promptcheck/cache` (or
`--cache-dir`), keyed by a sha256 of the provider, model, options, messages (including image
bytes), tools and sampling settings, so unchanged tests rerun instantly. Use `--no-cache` to bypass
it, or delete the folder to clear it. Reports show token usage per case and in total, plus
`cost_usd` when the provider reports it (LiteLLM does).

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

Options: `--promptcheck-provider ID`, `--promptcheck-prompt NAME`, `--promptcheck-tag TAG`,
`--promptcheck-exclude-tag TAG` (all repeatable), `--promptcheck-no-cache`,
`--promptcheck-cache-dir DIR`, `--promptcheck-replay-mode MODE` and
`--promptcheck-min-pass-rate RATE`. `-k`, `-x`, `--lf` and `--junitxml` work as usual; the model
output is attached to each junit test case as an `output` property.

Each suite file runs once, when its first selected test runs, so repeats and a replay cassette
cover the whole file. When the suite has `thresholds:` (or `--promptcheck-min-pass-rate` is given),
a `[thresholds]` test decides the outcome and failing cases are reported as `xfail`.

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

`run_suite` also takes `tags=`, `exclude_tags=`, `min_pass_rate=`, `cache_dir=` and `replay=`
(`"auto"` by default, `None` to disable, or a `promptcheck.replay.ReplaySettings`). Results carry
`result.metrics`, `result.thresholds` and `result.ok`.

Also available: `run_suite_async`, `parse_suite` (YAML text), `promptcheck.diff.compute_diff`,
`promptcheck.runner.merge_runs` and `check_rendering`, `promptcheck.metrics.compare_metrics`,
`promptcheck.results.load_report`, the provider registry in `promptcheck.providers`, and the
renderers in `promptcheck.report` (`render_json`, `render_html`, `render_table`).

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

      # Replay recorded model calls: real outputs, no model, no network
      - run: uv tool install "promptcheck-cli[replay]" --force
      - name: Replay suites from committed cassettes
        run: promptcheck run 'prompts/*.promptcheck.yaml' --replay-mode replay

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

Shipped in 0.2: Jinja2 template files with includes and front matter, tool-calling and JSONPath
assertions, images, CSV/JSONL/YAML datasets with tags, repeats with pass-rate thresholds,
baselines, token and cost reporting, LiteLLM and a public provider registry, llm-replay
cassettes, multi-suite runs.

Next:

- Native Anthropic and Gemini APIs, and Ollama's native API (LiteLLM covers them today)
- `similar` assertion (embedding similarity) using local embedding models
- Multi-turn agent loops: feed tool results back and assert on the final answer
- HTML diff report, baseline deltas in the HTML report, and a GitHub PR comment summary
- `promptcheck watch` to rerun on prompt file changes
- Streaming responses (time to first token)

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
