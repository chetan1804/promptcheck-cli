## What does this change?

<!-- A short description of the change and why it is needed. Link the issue it fixes: "Fixes #123". -->

## How was it tested?

<!-- New or updated tests, manual commands you ran, screenshots of the HTML report, etc. -->

## Checklist

- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run mypy src` passes
- [ ] `uv run coverage run -m pytest && uv run coverage report` passes (coverage ≥ 85%)
- [ ] Tests never call a real model (use the `mock` provider or an httpx mock transport)
- [ ] Docs updated (README / docs/) if behaviour or options changed
- [ ] `CHANGELOG.md` updated under "Unreleased"
