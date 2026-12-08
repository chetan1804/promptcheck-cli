# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/chetan1804/promptcheck-cli/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/chetan1804/promptcheck-cli/releases/tag/v0.1.0
