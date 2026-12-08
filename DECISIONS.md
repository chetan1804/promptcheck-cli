# Design Decisions

A running log of choices made while building promptcheck, with the reasoning.

1. **Templates use Jinja2 with `StrictUndefined`.** `{{var}}` is native Jinja syntax, so users also get
   filters/conditionals for free, and a missing variable fails loudly instead of rendering an empty string.
2. **Prompts may be given as a list or a mapping.** `prompts: {v1: "..."}` is the shortest form;
   `prompts: [{name: v1, file: prompts/v1.txt}]` is the explicit form. Both normalise to the same model.
   File paths resolve relative to the suite file. A prompt can also carry an optional `system` template.
3. **Assertion specs allow extra keys.** Built-ins use `value` (plus `threshold`, `rubric`, `provider` for
   `llm_judge`); custom assertions can read any extra key they like from the spec.
4. **Assertions validate their own config at load time.** `register_assertion(name, validator=...)` lets an
   assertion reject a bad `value` while loading, so errors point at e.g. `tests[2].assert[0].value`.
5. **Custom assertions are loaded through a `plugins:` list** in the suite (module names or `.py` paths
   relative to the suite), so `validate` and `run` know about them before checking assertion types.
6. **The mock provider is rule based and never cached.** Rules are regexes searched against the rendered
   prompt; first match wins, then `default_response`, else it echoes the prompt. Caching an instant,
   deterministic provider would only hide changes to the mock rules.
7. **The cache lives in `./.promptcheck/cache` relative to the working directory**, like `.pytest_cache`.
   Keys hash the provider type, normalised base URL, model, messages (role + content only), temperature
   and max_tokens. Entries are written atomically; failed requests are never cached; cached results keep
   their original latency so `latency_ms_max` stays meaningful.
8. **Retries cover HTTP 408/409/425/429/5xx, timeouts and connection errors**, with exponential backoff
   (0.5s · 2^n, capped at 8s, 3 retries by default). Other 4xx errors fail immediately because retrying
   cannot fix a bad request or a bad API key.
9. **The concurrency limit applies to provider requests, not whole test cases**, so `llm_judge` calls
   made while evaluating a case cannot deadlock against the semaphore.
10. **A provider error marks only that case as `error`**, which counts as a failure for the exit code,
    so one flaky request does not abort the run.
11. **`diff` runs both prompts in one run and pairs results by (provider, test index).** A regression is
    pass → fail/error, a fix is fail/error → pass. Errors count as failures so a candidate that crashes
    is never reported as "unchanged".
12. **The HTML report escapes everything and embeds no data as JS.** Model output is untrusted text, so
    it is rendered through Jinja2 autoescaping into `<pre>` blocks, and filtering reads `data-*`
    attributes. There are no external fonts, scripts or styles; it honours `prefers-color-scheme`.
13. **`--output json` without `--out` prints to stdout** (progress goes to stderr), so it pipes into
    `jq`. `--output html` without `--out` writes `promptcheck-report.html`.
14. **`json_schema` takes the schema inline** (a YAML mapping, or a JSON string), validated with
    `check_schema` at load time. The draft is picked from `$schema`, defaulting to the newest draft.
    Like `json_valid`, a surrounding Markdown code fence is stripped first, because chat models add one so
    often.
15. **`llm_judge` picks its judge in this order:** the assertion's `provider`, then `judge.provider`,
    then the suite's first provider. The judge is asked for `{"score": 1-5, "reason": ...}`; the parser
    also accepts `score: N` text as a fallback. Judge calls share the run's cache, retries and
    concurrency limit. A judge failure fails only that assertion, with the reason shown.
16. **Every `provider:` key on an assertion is checked against the declared providers at load time.**
17. **The pytest plugin runs one case per pytest item** (`<test>[<prompt>-<provider>]`), so `-k`,
    `-x`, `--lf` and junit XML work as usual; the model output is recorded as a junit `output`
    property. Invalid suites surface as collection errors that show the field-level message.
18. **Coverage is measured with `coverage run -m pytest`, not pytest-cov**, because the `pytest11`
    entry point imports promptcheck before pytest-cov starts, which would under-count module-level
    lines.
19. **Examples are named `*.promptcheck.yaml`, each ships an `ollama` and a `mock` provider**, and a test
    (`tests/test_examples.py`) runs them with the mock so they cannot rot. The diff example's mock is
    scripted so v2 fixes two cases and regresses one, to show a failing CI gate.
20. **Open issue: the PyPI name `promptcheck` is already registered by another project** (found
    2026-12-08; v0.1.0b6, "CI-first prompt testing framework for LLMs"). The code keeps the requested
    name. Before the first release, pick a free distribution name (e.g. `promptcheck-llm`), change
    `[project].name` in `pyproject.toml`, the PyPI badge/URLs in the README and the `environment.url`
    in `release.yml`. The import name `promptcheck` can stay, though it would clash if both packages
    were installed in one environment.
