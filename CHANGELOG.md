# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-10

Fully backward compatible: v0.1.0 suites load, run and report exactly as before.

### Added

- **Template files:** Jinja2 `FileSystemLoader` with `template_dirs`, `{% include %}` /
  `{% import %}`, `system_file`, multi-turn `messages:` (inline or file per message), and YAML
  front matter merged into prompt `metadata` (shown in JSON and HTML reports).
- **Provider registry:** `register_provider`, `unregister_provider`, `get_provider_type` and
  `available_providers` in `promptcheck.providers`; `Provider.validate_config` for load-time checks;
  provider `options` passed through to the request.
- **LiteLLM provider** (`type: litellm`, extra `promptcheck-cli[litellm]`): `litellm.acompletion`
  with retryable/fatal error mapping, `api_base` from `base_url`, and cost reporting.
- **Structured output and tools:** `response_format` (prompt level, overridable per provider),
  `tools` / `tools_file` / `tool_choice`, tool calls and token usage on responses, mock rules with
  `tool_calls` and `usage`, and `ctx.response` / `ctx.expected` / `ctx.tags` for custom assertions.
- **Assertions:** `json_path` (dependency-free JSONPath subset with `equals`, `in`, `regex`,
  `approx`, `exists`), `tool_called` (`any` / `all` / `exact` / `ordered`), `no_tool_call` and
  `tool_args`. Reports show tool calls when a model answers only with tools.
- **Images:** `images:` per test and in `defaults`, attached as `image_url` parts (local png, jpg,
  webp and gif files as base64 data URLs); image bytes are part of the cache key; PDFs get a clear
  error.
- **Datasets:** `tests_file:` with JSONL, YAML or CSV cases (CSV reserves `description`, `expected`
  and `;`-separated `tags`); errors point at the dataset file and line.
- **`expected`** on test cases, available in templates; every string assertion option is now a
  template (`value: "{{ expected }}"`, keeping native types for a single expression).
- **Tags:** `tags:` on cases, `--tag` / `--exclude-tag` (CLI) and `--promptcheck-tag` /
  `--promptcheck-exclude-tag` (pytest), tags in reports, per-tag metrics.
- **Repeats and thresholds:** `repeat:` with `min_pass_rate:` (suite or case; repeats bypass the
  cache and record every attempt), `thresholds:` (`pass_rate`, `per_tag`, per-assertion
  `mean_score` / `min_score` / `pass_rate`, `latency_p95_ms`) that decide the exit code and pytest
  status, and `--min-pass-rate`.
- **Metrics** block in the JSON report: pass rates overall, per group, per tag and per assertion
  type, judge score mean/min, latency p50/p95, tokens, cost and cache hits.
- **Baselines:** `--baseline previous.json --max-drop 0.05` with a delta table; regressions exit 1.
- **llm-replay integration** (extra `promptcheck-cli[replay]`): suite `replay: {cassette, mode}`,
  `--replay-mode` / `--cassette-dir` (CLI > `LLM_REPLAY_*` env > suite); the response cache is off
  while replaying unless `--cache` is given; a replay miss is a configuration error (exit 2).
  pytest: `--promptcheck-replay-mode`, and llm-replay's `--llm-replay-mode` / `--llm-replay-dir`
  are respected.
- **CLI:** several suite paths or globs per `run` with one combined report; `list-assertions`;
  `list-providers`; `validate` now renders every case's prompt and assertion templates; `--cache`
  / `--cache-dir` (also `--promptcheck-cache-dir` in pytest); token and cost totals in the terminal
  summary and HTML report; a Thresholds section in the HTML report.
- Examples: `finpilot_style` (template files, CSV dataset, `json_path`, tools, repeat with
  thresholds, committed cassettes; runs offline), `receipt-images` and `litellm`.

### Changed

- The pytest plugin runs each suite file once (for all of its selected tests) instead of once per
  test, so repeats and replay cassettes cover the whole file. With thresholds, a `[thresholds]`
  item decides the outcome and failing cases are reported as `xfail`.
- `CACHE_VERSION` is now 2 (the key includes tools, `tool_choice`, `response_format`, provider
  options and image hashes), so existing cache entries are not reused.

## [0.1.0] - 2026-12-08

### Added

- First release, published on PyPI as `promptcheck-cli` (import name and command: `promptcheck`).
- YAML suite format: named prompts (inline or from files, optional system prompt) with `{{var}}`
  templating, providers, tests, default vars/assertions, judge settings and assertion plugins.
- Validation errors that name the exact field and YAML line, e.g. `tests[2].assert[0].type (line 14)`.
- Providers: `openai_compat` (Ollama, vLLM, LM Studio, OpenAI and other compatible servers) and a
  rule-based offline `mock` provider. Local Ollama `llama3.2` is the default.
- Assertions: `contains`, `icontains`, `not_contains`, `equals`, `starts_with`, `regex`,
  `json_valid`, `json_schema`, `min_length`, `max_length`, `latency_ms_max`, `llm_judge`, plus
  `@register_assertion` for custom Python assertions.
- Async runner with a concurrency limit, exponential-backoff retries on 429/5xx/timeouts and a
  sha256-keyed disk cache in `.promptcheck/cache` (`--no-cache` to bypass).
- CLI: `promptcheck init`, `run`, `diff` and `validate`. Exit code 1 on failures or regressions.
- Reports: rich terminal table, versioned JSON schema and a self-contained HTML report.
- pytest plugin that collects `*.promptcheck.yaml` files.
- Python API: `load_suite`, `run_suite`, `run_suite_async`.

[Unreleased]: https://github.com/chetan1804/promptcheck-cli/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/chetan1804/promptcheck-cli/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/chetan1804/promptcheck-cli/releases/tag/v0.1.0
