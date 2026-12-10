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
| [finpilot_style](finpilot_style/) | Template files with include + front matter, CSV dataset with `expected` and tags, `json_path`, tools (`tool_called`, `tool_args`), `repeat: 3` with thresholds, committed llm-replay cassettes | `promptcheck run examples/finpilot_style/*.promptcheck.yaml --replay-mode replay` (needs `promptcheck-cli[replay]`) |
| [receipt-images](receipt-images/) | `images:` in defaults, `json_path` with `approx` on `{{ expected }}` | `promptcheck run examples/receipt-images/receipts.promptcheck.yaml -p mock` |
| [litellm](litellm/) | The `litellm` provider type with `options` | `promptcheck run examples/litellm/litellm.promptcheck.yaml -p mock` |

Swap `-p mock` for `-p ollama` to hit `llama3.2` on `http://localhost:11434/v1` (the `litellm`
example needs `promptcheck-cli[litellm]`; `receipt-images` needs a vision model such as
`llama3.2-vision`).

**About the finpilot_style cassettes:** they were *not* recorded from a real model. They come
from the scripted stand-in server in
[`finpilot_style/record_cassettes.py`](finpilot_style/record_cassettes.py), so the example is
deterministic (one route is deliberately flaky to show `repeat`). Re-create them with that
script, or record your own model with `--replay-mode record`.

The suites are named `*.promptcheck.yaml`, so `pytest examples/` also runs them through the pytest
plugin (add `--promptcheck-provider mock` to stay offline).
