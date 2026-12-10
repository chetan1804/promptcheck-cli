"""Load test cases from JSONL, YAML or CSV files (the suite's ``tests_file:``).

Every row becomes one case. Keys that are case fields (``description``, ``vars``, ``assert``,
``expected``, ``tags``, ``images``, ``repeat``, ``min_pass_rate``) keep their meaning; any other
key becomes a template variable, so flat rows such as ``{"question": "...", "expected": "x"}``
work without nesting. In CSV files only ``description``, ``tags`` (``;``-separated) and
``expected`` are reserved: every other column is a variable.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CASE_KEYS = frozenset(
    {"description", "vars", "assert", "expected", "tags", "images", "repeat", "min_pass_rate"}
)
CSV_RESERVED = ("description", "tags", "expected")
SUFFIXES = (".jsonl", ".yaml", ".yml", ".csv")


class DatasetError(ValueError):
    """A dataset file cannot be read or has a malformed row; ``line`` is 1-based."""

    def __init__(self, source: str, message: str, line: int | None = None) -> None:
        self.source = source
        self.line = line
        super().__init__(message)


@dataclass(frozen=True)
class DatasetRow:
    """One case loaded from a dataset file, with where it came from."""

    case: dict[str, Any]
    source: str
    """The file name as written in ``tests_file``."""
    row: int
    """1-based row number among the file's cases."""
    line: int
    """1-based line in the file where the row starts."""


def load_dataset(relative: str, base_dir: Path) -> list[DatasetRow]:
    """Read ``relative`` (resolved against ``base_dir``) into case mappings.

    Raises:
        DatasetError: for unreadable files, unknown extensions, malformed rows or empty files.
    """
    suffix = Path(relative).suffix.lower()
    if suffix not in SUFFIXES:
        raise DatasetError(relative, f"unsupported dataset type; use {', '.join(SUFFIXES)}")
    try:
        text = (base_dir / relative).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise DatasetError(relative, f"cannot read dataset: {exc.strerror}") from None
    if suffix == ".jsonl":
        records = _jsonl(text, relative)
    elif suffix == ".csv":
        records = _csv(text, relative)
    else:
        records = _yaml(text, relative)
    if not records:
        raise DatasetError(relative, "dataset contains no test cases")
    rows: list[DatasetRow] = []
    for number, (line, record, flat) in enumerate(records, start=1):
        case = to_case(record) if flat else record
        case.setdefault("description", f"{relative} row {number}")
        rows.append(DatasetRow(case=case, source=relative, row=number, line=line))
    return rows


def to_case(record: dict[str, Any]) -> dict[str, Any]:
    """Split a flat record into case fields and ``vars`` (explicit ``vars`` entries win)."""
    case = {key: value for key, value in record.items() if key in CASE_KEYS}
    extra = {key: value for key, value in record.items() if key not in CASE_KEYS}
    if extra:
        explicit = case.get("vars")
        if explicit is None:
            case["vars"] = extra
        elif isinstance(explicit, dict):
            case["vars"] = {**extra, **explicit}
        # anything else is left alone so validation reports the bad ``vars``
    return case


Record = tuple[int, dict[str, Any], bool]
"""(line, mapping, whether the mapping still needs :func:`to_case`)."""


def _jsonl(text: str, source: str) -> list[Record]:
    records: list[Record] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(source, f"invalid JSON: {exc.msg}", line_number) from None
        if not isinstance(value, dict):
            raise DatasetError(source, "each line must be a JSON object", line_number)
        records.append((line_number, value, True))
    return records


def _yaml(text: str, source: str) -> list[Record]:
    try:
        data = yaml.safe_load(text)
        node = yaml.compose(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = mark.line + 1 if mark is not None else None
        problem = getattr(exc, "problem", None) or str(exc)
        raise DatasetError(source, f"YAML syntax error: {problem}", line) from None
    if isinstance(data, dict) and "tests" in data and isinstance(node, yaml.MappingNode):
        data = data["tests"]
        node = next(v for k, v in node.value if getattr(k, "value", None) == "tests")
    if data is None:
        return []
    if not isinstance(data, list) or not isinstance(node, yaml.SequenceNode):
        raise DatasetError(source, "must be a list of test cases (or a mapping with 'tests')", 1)
    records: list[Record] = []
    for item, item_node in zip(data, node.value, strict=True):
        line = int(item_node.start_mark.line) + 1
        if not isinstance(item, dict):
            raise DatasetError(source, "each test case must be a mapping", line)
        records.append((line, item, True))
    return records


def _csv(text: str, source: str) -> list[Record]:
    reader = csv.DictReader(io.StringIO(text))
    header = reader.fieldnames
    if not header:
        return []
    blank = [i + 1 for i, name in enumerate(header) if not name.strip()]
    if blank:
        raise DatasetError(source, f"header column {blank[0]} has no name", 1)
    records: list[Record] = []
    start = reader.line_num + 1
    for row in reader:
        line = start
        start = reader.line_num + 1
        if None in row:
            raise DatasetError(source, "row has more cells than the header", line)
        cells = {key.strip(): ("" if value is None else value) for key, value in row.items()}
        if not any(value.strip() for value in cells.values()):
            continue
        case: dict[str, Any] = {}
        if cells.get("description", "").strip():
            case["description"] = cells["description"].strip()
        tags = [t.strip() for t in cells.get("tags", "").split(";") if t.strip()]
        if tags:
            case["tags"] = tags
        if cells.get("expected", "") != "":
            case["expected"] = cells["expected"]
        variables = {k: v for k, v in cells.items() if k not in CSV_RESERVED}
        if variables:
            case["vars"] = variables
        records.append((line, case, False))
    return records
