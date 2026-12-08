"""Files written by ``promptcheck init``."""

from __future__ import annotations

from pathlib import Path

EXAMPLE_SUITE = """\
# promptcheck example suite. Run it with:
#   promptcheck run example.promptcheck.yaml --provider mock     (offline, no model needed)
#   promptcheck run example.promptcheck.yaml --provider ollama   (needs `ollama pull llama3.2`)
description: Sentiment classifier

prompts:
  v1:
    file: prompts/sentiment_v1.txt
  v2:
    system: You are a precise sentiment classifier. Reply with exactly one lowercase word.
    template: |
      Classify the sentiment of this review as positive, negative or neutral.
      Review: {{review}}
      Sentiment:

providers:
  - id: ollama
    type: openai_compat
    base_url: http://localhost:11434/v1
    model: llama3.2
    temperature: 0
  - id: mock
    type: mock
    responses:
      - match: "love|great|excellent"
        output: positive
      - match: "broke|terrible|refund"
        output: negative
    default_response: neutral

defaults:
  assert:
    - type: max_length
      value: 20

tests:
  - description: clearly positive review
    vars:
      review: I love this kettle, it boils in a minute. Great value!
    assert:
      - type: icontains
        value: positive
  - description: clearly negative review
    vars:
      review: It broke after two days and support ignored my refund request.
    assert:
      - type: icontains
        value: negative
      - type: not_contains
        value: positive
  - description: neutral review
    vars:
      review: The package arrived on Tuesday.
    assert:
      - type: regex
        value: "^\\\\s*neutral\\\\s*$"
        ignore_case: true
"""

EXAMPLE_PROMPT = """\
What is the sentiment of the following review? Answer positive, negative or neutral.

{{review}}
"""

SUITE_FILE = "example.promptcheck.yaml"
PROMPT_FILE = Path("prompts") / "sentiment_v1.txt"


def write_example(directory: Path, *, force: bool = False) -> list[Path]:
    """Write the example suite and prompt into ``directory``; return the files written.

    Raises:
        FileExistsError: if a target file exists and ``force`` is false.
    """
    targets = {directory / SUITE_FILE: EXAMPLE_SUITE, directory / PROMPT_FILE: EXAMPLE_PROMPT}
    existing = [p for p in targets if p.exists()]
    if existing and not force:
        names = ", ".join(str(p) for p in existing)
        raise FileExistsError(f"refusing to overwrite {names} (use --force)")
    for path, content in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return list(targets)
