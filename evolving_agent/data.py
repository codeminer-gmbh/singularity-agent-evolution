"""Bounded, dependency-free inspection of common structured data files.

The model can always write an ad-hoc Python script, but discovering a dataset should
not require executing workspace content or spending a command round trip.  This
module gives CSV/TSV, JSON/JSONL, and SQLite files one predictable, read-only
preview surface with useful schema and column summaries.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from collections import Counter
from pathlib import PurePosixPath
from typing import Any, Sequence


class DataError(Exception):
    """Structured data could not be safely recognized or inspected."""


_MAX_COLUMNS = 200
_MAX_SCAN_ROWS = 10_000
_MAX_CELL_CHARACTERS = 500
_MAX_QUERY_SOURCE_ROWS = 200_000
_MAX_QUERY_VM_STEPS = 5_000_000
_MAX_QUERY_OUTPUT_CHARACTERS = 100_000


def inspect_data(
    data: bytes,
    filename: str,
    *,
    format_name: str = "auto",
    table: str | None = None,
    start_row: int = 1,
    max_rows: int = 20,
) -> str:
    """Return a bounded structural and row preview of a supported dataset."""
    if start_row < 1 or max_rows < 1 or max_rows > 100:
        raise DataError("start_row must be positive and max_rows must be from 1 to 100.")
    chosen = _choose_format(filename, format_name, data)
    try:
        if chosen in {"csv", "tsv"}:
            if table is not None:
                raise DataError("'table' is only valid for SQLite data.")
            return _inspect_delimited(data, chosen, start_row, max_rows)
        if chosen in {"json", "jsonl"}:
            if table is not None:
                raise DataError("'table' is only valid for SQLite data.")
            return _inspect_json(data, chosen, start_row, max_rows)
        if chosen == "sqlite":
            return _inspect_sqlite(data, table, start_row, max_rows)
    except DataError:
        raise
    except (csv.Error, UnicodeError, json.JSONDecodeError, sqlite3.Error, ValueError) as bad:
        raise DataError(f"The {chosen} data is malformed or unsupported: {bad}") from bad
    raise DataError(f"Unsupported data format {chosen!r}.")


def query_data(
    data: bytes,
    filename: str,
    query: str,
    *,
    format_name: str = "auto",
    max_rows: int = 100,
) -> str:
    """Run one bounded, read-only SQLite query over a supported dataset.

    SQLite files retain their own table names. Delimited and JSON inputs are
    normalized into a table named ``data``. SQL provides grouping, window
    functions, CTEs, and date/string operations without executing workspace code.
    """
    if not isinstance(query, str) or not query.strip():
        raise DataError("query must be a non-blank SQL string.")
    if len(query) > 20_000:
        raise DataError("query must be no longer than 20000 characters.")
    if max_rows < 1 or max_rows > 500:
        raise DataError("max_rows must be from 1 to 500.")
    # execute() rejects multiple statements. This gives a clearer error, while
    # the authorizer is the security boundary because WITH can precede mutation.
    first = query.lstrip().split(None, 1)[0].casefold() if query.strip() else ""
    if first not in {"select", "with"}:
        raise DataError("Only a SELECT or WITH query is allowed.")

    chosen = _choose_format(filename, format_name, data)
    connection = sqlite3.connect(":memory:")
    try:
        if chosen == "sqlite":
            if not data.startswith(b"SQLite format 3\x00"):
                raise DataError("The file does not have a valid SQLite header.")
            connection.deserialize(data)
        else:
            names, rows = _tabular_rows(data, chosen)
            _load_rows(connection, names, rows)

        connection.execute("PRAGMA query_only = ON")
        allowed = {
            sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
        }

        def authorize(action: int, _one: str | None, _two: str | None,
                      _database: str | None, _trigger: str | None) -> int:
            return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

        connection.set_authorizer(authorize)
        remaining = _MAX_QUERY_VM_STEPS

        def progress() -> int:
            nonlocal remaining
            remaining -= 1_000
            return 1 if remaining <= 0 else 0

        connection.set_progress_handler(progress, 1_000)
        cursor = connection.execute(query)
        if cursor.description is None:
            raise DataError("The query did not produce a result set.")
        names = [item[0] for item in cursor.description]
        if len(names) > _MAX_COLUMNS:
            raise DataError(f"Query results may have at most {_MAX_COLUMNS} columns.")
        rows = cursor.fetchmany(max_rows + 1)
        has_more = len(rows) > max_rows
        rows = rows[:max_rows]
        lines = [f"Query result: {len(names)} columns", " | ".join(names)]
        if not rows:
            lines.append("(no rows)")
        clipped = False
        used = sum(len(item) + 1 for item in lines)
        for row in rows:
            line = " | ".join(_display(value) for value in row)
            if used + len(line) > _MAX_QUERY_OUTPUT_CHARACTERS:
                clipped = True
                break
            lines.append(line)
            used += len(line) + 1
        if has_more or clipped:
            reason = "output bound" if clipped else f"max_rows={max_rows}"
            lines.append(f"[results truncated by {reason}; refine the query or use LIMIT/OFFSET]")
        return "\n".join(lines)
    except DataError:
        raise
    except (csv.Error, UnicodeError, json.JSONDecodeError, sqlite3.Error, ValueError) as bad:
        if "interrupted" in str(bad).casefold():
            raise DataError("The query exceeded the bounded SQLite execution budget.") from bad
        raise DataError(f"The {chosen} data or SQL query is malformed or unsupported: {bad}") from bad
    finally:
        connection.close()


def _tabular_rows(data: bytes, chosen: str) -> tuple[list[str], list[list[Any]]]:
    """Normalize a non-SQLite supported input for the SQL query surface."""
    if chosen in {"csv", "tsv"}:
        text = _text(data)
        if chosen == "tsv":
            dialect: csv.Dialect | str = "excel-tab"
        else:
            try:
                dialect = csv.Sniffer().sniff(text[:65_536], delimiters=",;|\t")
            except csv.Error:
                dialect = "excel"
        reader = csv.reader(io.StringIO(text, newline=""), dialect)
        try:
            raw_names = next(reader)
        except StopIteration as empty:
            raise DataError("The delimited file is empty.") from empty
        if not raw_names or len(raw_names) > _MAX_COLUMNS:
            raise DataError(f"Delimited data must have 1 to {_MAX_COLUMNS} columns.")
        names = _unique_headers(raw_names)
        rows = []
        for number, row in enumerate(reader, 1):
            if number > _MAX_QUERY_SOURCE_ROWS:
                raise DataError(f"SQL querying is limited to {_MAX_QUERY_SOURCE_ROWS} source rows.")
            rows.append((row + [None] * len(names))[:len(names)])
        return names, rows

    text = _text(data)
    if chosen == "jsonl":
        values = []
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    values.append(json.loads(line))
                except json.JSONDecodeError as bad:
                    raise DataError(f"JSONL is malformed on line {number}: {bad.msg}.") from bad
    elif chosen == "json":
        decoded = json.loads(text)
        values = decoded if isinstance(decoded, list) else [decoded]
    else:
        raise DataError(f"Unsupported query data format {chosen!r}.")
    if len(values) > _MAX_QUERY_SOURCE_ROWS:
        raise DataError(f"SQL querying is limited to {_MAX_QUERY_SOURCE_ROWS} source rows.")
    if not values:
        return ["value"], []
    if all(isinstance(value, dict) for value in values):
        raw_names: list[str] = []
        seen: set[str] = set()
        for value in values:
            for key in value:
                name = str(key)
                if name not in seen:
                    seen.add(name)
                    raw_names.append(name)
                if len(raw_names) > _MAX_COLUMNS:
                    raise DataError(f"JSON objects may have at most {_MAX_COLUMNS} distinct fields.")
        names = _unique_headers(raw_names or ["value"])
        if raw_names:
            rows = [[_sql_value(value.get(raw)) for raw in raw_names] for value in values]
        else:
            rows = [[None] for _value in values]
        return names, rows
    return ["value"], [[_sql_value(value)] for value in values]


def _sql_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bytes)):
        return value
    if isinstance(value, bool):
        return int(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load_rows(connection: sqlite3.Connection, names: list[str], rows: list[list[Any]]) -> None:
    declarations = ", ".join(_quote(name) for name in names)
    connection.execute(f"CREATE TABLE data ({declarations})")
    if rows:
        placeholders = ",".join("?" for _ in names)
        connection.executemany(f"INSERT INTO data VALUES ({placeholders})", rows)


def _choose_format(filename: str, requested: str, data: bytes) -> str:
    allowed = {"auto", "csv", "tsv", "json", "jsonl", "sqlite"}
    normalized = requested.strip().lower()
    if normalized not in allowed:
        raise DataError(f"format must be one of: {', '.join(sorted(allowed))}.")
    if normalized != "auto":
        return normalized
    suffix = PurePosixPath(filename.lower()).suffix
    by_suffix = {
        ".csv": "csv", ".tsv": "tsv", ".tab": "tsv", ".json": "json",
        ".jsonl": "jsonl", ".ndjson": "jsonl", ".sqlite": "sqlite",
        ".sqlite3": "sqlite", ".db": "sqlite",
    }
    if suffix in by_suffix:
        return by_suffix[suffix]
    if data.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    head = data.lstrip()[:1]
    if head in {b"[", b"{"}:
        return "json"
    raise DataError(
        "Could not infer the data format from the filename or content; supply format explicitly."
    )


def _text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as bad:
        raise DataError(f"Text data must be UTF-8 (invalid byte at offset {bad.start}).") from bad


def _inspect_delimited(data: bytes, kind: str, start: int, maximum: int) -> str:
    text = _text(data)
    sample = text[:65_536]
    if kind == "tsv":
        dialect: csv.Dialect | str = "excel-tab"
    else:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;|\t")
        except csv.Error:
            dialect = "excel"
    reader = csv.reader(io.StringIO(text, newline=""), dialect)
    try:
        header = next(reader)
    except StopIteration as empty:
        raise DataError("The delimited file is empty.") from empty
    if not header or len(header) > _MAX_COLUMNS:
        raise DataError(f"Delimited data must have 1 to {_MAX_COLUMNS} columns.")
    names = _unique_headers(header)
    stats = [_ColumnStats() for _ in names]
    preview: list[list[Any]] = []
    total = 0
    truncated_scan = False
    for row in reader:
        total += 1
        normalized = [
            cell if cell != "" else None
            for cell in (row + [""] * len(names))[:len(names)]
        ]
        if total <= _MAX_SCAN_ROWS:
            for value, summary in zip(normalized, stats):
                summary.add(value)
        else:
            truncated_scan = True
        if start <= total < start + maximum:
            preview.append(normalized)
    delimiter = getattr(dialect, "delimiter", "\t" if kind == "tsv" else ",")
    lines = [
        f"Format: {kind.upper()} (delimiter {delimiter!r})",
        f"Rows: {total}; columns: {len(names)}"
        + (f"; statistics scan limited to {_MAX_SCAN_ROWS} rows" if truncated_scan else ""),
        "Columns:",
    ]
    lines.extend(f"- {name}: {summary.render()}" for name, summary in zip(names, stats))
    lines.extend(_render_rows(names, preview, start, total))
    return "\n".join(lines)


def _unique_headers(headers: Sequence[str]) -> list[str]:
    result: list[str] = []
    used: Counter[str] = Counter()
    for index, raw in enumerate(headers, 1):
        base = raw.strip() or f"column_{index}"
        used[base] += 1
        result.append(base if used[base] == 1 else f"{base}_{used[base]}")
    return result


class _ColumnStats:
    def __init__(self) -> None:
        self.nonempty = 0
        self.types: Counter[str] = Counter()
        self.values: set[str] = set()
        self.distinct_overflow = False

    def add(self, value: Any) -> None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return
        self.nonempty += 1
        self.types[_value_type(value)] += 1
        if len(self.values) < 1001:
            self.values.add(_display(value))
        else:
            self.distinct_overflow = True

    def render(self) -> str:
        types = ", ".join(f"{name} {count}" for name, count in self.types.most_common()) or "empty"
        distinct = ">1000" if self.distinct_overflow or len(self.values) > 1000 else str(len(self.values))
        return f"non-null {self.nonempty}, distinct {distinct}, inferred {types}"


def _value_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, (dict, list)):
        return type(value).__name__
    text = str(value).strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return "boolean"
    try:
        int(text)
        return "integer"
    except ValueError:
        try:
            number = float(text)
            return "number" if math.isfinite(number) else "text"
        except ValueError:
            return "text"


def _inspect_json(data: bytes, kind: str, start: int, maximum: int) -> str:
    text = _text(data)
    if kind == "jsonl":
        records = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as bad:
                raise DataError(f"JSONL line {number} is invalid: {bad.msg}.") from bad
        root_kind = "JSONL"
    else:
        value = json.loads(text)
        records = value if isinstance(value, list) else [value]
        root_kind = f"JSON {type(value).__name__}"
    total = len(records)
    selected = records[start - 1:start - 1 + maximum]
    lines = [f"Format: {root_kind}", f"Records: {total}", "Schema (observed, bounded depth):"]
    lines.extend(_schema_lines(records[:_MAX_SCAN_ROWS]))
    lines.extend(_render_json_rows(selected, start, total))
    return "\n".join(lines)


def _schema_lines(values: Sequence[Any]) -> list[str]:
    if not values:
        return ["- (no records)"]
    if all(isinstance(value, dict) for value in values):
        keys: list[str] = []
        seen: set[str] = set()
        for value in values:
            for key in value:
                key = str(key)
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
                if len(keys) >= _MAX_COLUMNS:
                    break
        output = []
        for key in keys:
            present = [value.get(key) for value in values if key in value]
            types = Counter(_value_type(item) for item in present if item is not None)
            rendered = ", ".join(types) or "null"
            output.append(f"- {key}: {rendered}; present {len(present)}/{len(values)}")
        if len(seen) >= _MAX_COLUMNS:
            output.append(f"- ... schema limited to {_MAX_COLUMNS} fields")
        return output
    types = Counter(_value_type(value) for value in values)
    return ["- values: " + ", ".join(f"{kind} {count}" for kind, count in types.items())]


def _render_json_rows(rows: Sequence[Any], start: int, total: int) -> list[str]:
    lines = [f"Preview (records {start}-{min(start + len(rows) - 1, total)}):"]
    if not rows:
        lines.append("(no records in requested range)")
    for number, value in enumerate(rows, start):
        compact = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
        lines.append(f"{number}: {_clip(compact)}")
    if start + len(rows) <= total:
        lines.append(f"[more: call again with start_row={start + len(rows)}]")
    return lines


def _inspect_sqlite(data: bytes, table: str | None, start: int, maximum: int) -> str:
    if not data.startswith(b"SQLite format 3\x00"):
        raise DataError("The file does not have a valid SQLite header.")
    connection = sqlite3.connect(":memory:")
    try:
        connection.deserialize(data)
        connection.execute("PRAGMA query_only = ON")
        objects = connection.execute(
            "SELECT name, type FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        if table is None:
            lines = ["Format: SQLite", f"Tables/views: {len(objects)}"]
            for name, kind in objects:
                columns = connection.execute(f"PRAGMA table_info({_quote(name)})").fetchall()
                description = ", ".join(f"{row[1]} {row[2] or 'ANY'}" for row in columns)
                lines.append(f"- {name} ({kind}): {description}")
            lines.append("Supply table to preview rows and column statistics.")
            return "\n".join(lines)
        available = {name for name, _ in objects}
        if table not in available:
            raise DataError(f"No table or view named {table!r}; available: {', '.join(sorted(available)) or '(none)' }.")
        quoted = _quote(table)
        columns = connection.execute(f"PRAGMA table_info({quoted})").fetchall()
        names = [row[1] for row in columns]
        if len(names) > _MAX_COLUMNS:
            raise DataError(f"The table has more than {_MAX_COLUMNS} columns.")
        total = connection.execute(f"SELECT count(*) FROM {quoted}").fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM {quoted} LIMIT ? OFFSET ?", (maximum, start - 1)
        ).fetchall()
        lines = ["Format: SQLite", f"Table: {table}; rows: {total}; columns: {len(names)}", "Columns:"]
        for row in columns:
            lines.append(f"- {row[1]}: declared {row[2] or 'ANY'}" + (", primary key" if row[5] else ""))
        lines.extend(_render_rows(names, rows, start, total))
        return "\n".join(lines)
    finally:
        connection.close()


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _render_rows(names: Sequence[str], rows: Sequence[Sequence[Any]], start: int, total: int) -> list[str]:
    lines = [f"Preview (rows {start}-{min(start + len(rows) - 1, total)}):", " | ".join(names)]
    if not rows:
        lines.append("(no rows in requested range)")
    for row in rows:
        lines.append(" | ".join(_display(value) for value in row))
    if start + len(rows) <= total:
        lines.append(f"[more: call again with start_row={start + len(rows)}]")
    return lines


def _display(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<blob {len(value)} bytes>"
    return _clip(str(value).replace("\r", "\\r").replace("\n", "\\n"))


def _clip(value: str) -> str:
    if len(value) <= _MAX_CELL_CHARACTERS:
        return value
    return value[:_MAX_CELL_CHARACTERS] + "..."
