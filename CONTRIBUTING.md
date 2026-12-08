# Contributing to promptcheck

Thanks for your interest in improving promptcheck! Bug reports, docs fixes, new assertion types and
provider integrations are all welcome.

## Development setup

You need [uv](https://docs.astral.sh/uv/). Everything else, Python included, is installed by uv.

```bash
git clone https://github.com/chetan1804/promptcheck-cli
cd promptcheck-cli
uv sync                      # creates .venv with runtime + dev dependencies
uv run promptcheck --help
```

## Checks

Run all of these before opening a pull request. CI runs the same commands on Python 3.10–3.13 on
Linux, macOS and Windows.

```bash
uv run ruff check .          # lint
uv run ruff format .         # format (CI runs --check)
uv run mypy src              # strict type checking
uv run coverage run -m pytest && uv run coverage report   # tests, coverage must stay ≥ 85%
```

> Use `coverage run -m pytest` rather than `pytest --cov`. promptcheck registers a pytest plugin, so
> the package is imported before pytest-cov would start measuring.

## Ground rules

- **Tests never call a real model.** Use the `mock` provider, or an `httpx.MockTransport` passed via
  `transport=` (see `tests/helpers.py`). An autouse fixture blocks real network access, so a test
  that tries to reach a server fails loudly.
- **Everything must work at zero cost.** Defaults point at local Ollama; never require a paid API.
- **Full type hints.** `mypy --strict` must pass.
- **No TODOs or stubs in merged code.** Open an issue instead.
- **Errors should help the user fix the problem.** Configuration errors must name the field (and
  ideally the YAML line) that is wrong.
- Update `README.md` / `docs/` when behaviour or options change, and add an entry under
  "Unreleased" in `CHANGELOG.md`.

## Project layout

```
src/promptcheck/
  config.py            suite models, YAML loading, error locations
  template.py          {{var}} rendering (Jinja2, strict undefined)
  assertions/          registry (base.py) and built-in assertion types
  providers/           provider interface, openai_compat and mock
  runner.py            async execution, retries, cache integration
  cache.py             on-disk response cache
  diff.py              base vs candidate comparison
  report/              terminal table, JSON and HTML renderers
  cli.py               Typer CLI
  pytest_plugin.py     *.promptcheck.yaml collection
tests/                 unit, CLI (CliRunner) and plugin (pytester) tests
examples/              runnable suites (mock + Ollama)
```

## Adding a built-in assertion

1. Implement it in `src/promptcheck/assertions/` with `@register_assertion("name", validator=...)`.
   The validator should raise `ValueError` with a clear message for bad config.
2. Add passing, failing and invalid-config tests.
3. Document it in the README assertion table.

## Releasing (maintainers)

1. Bump `__version__` in `src/promptcheck/_version.py` and move "Unreleased" entries in
   `CHANGELOG.md` under the new version.
2. Commit, then tag: `git tag v0.2.0 && git push origin v0.2.0`.
3. The `Release` workflow tests, builds and publishes to PyPI through trusted publishing, then creates
   a GitHub release.

## Code of conduct

Be kind and constructive. Harassment or discrimination of any kind is not tolerated.
