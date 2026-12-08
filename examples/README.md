# Examples

Every example runs offline with the `mock` provider and against a real local model with Ollama.

```bash
# one-time setup for real-model runs (free, local)
ollama pull llama3.2
```

| Example | What it shows | Offline command |
| --- | --- | --- |
| [support-classifier](support-classifier/) | Prompt loaded from a file, default assertions, regex + icontains | `promptcheck run examples/support-classifier/support.promptcheck.yaml -p mock` |
| [json-extraction](json-extraction/) | System prompt, `json_valid`, `json_schema`, `llm_judge` | `promptcheck run examples/json-extraction/extraction.promptcheck.yaml -p mock` |
| [prompt-diff](prompt-diff/) | `promptcheck diff` between prompt v1 and v2 | `promptcheck diff examples/prompt-diff/spam.promptcheck.yaml --base v1 --candidate v2 -p mock` |

Swap `-p mock` for `-p ollama` to hit `llama3.2` on `http://localhost:11434/v1`.

The suites are named `*.promptcheck.yaml`, so `pytest examples/` also runs them through the pytest
plugin (add `--promptcheck-provider mock` to stay offline).
