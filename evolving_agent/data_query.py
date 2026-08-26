"""Bounded, read-only SQL analytics for structured workspace data."""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from typing import Any

from evolving_agent.data import DataError, _choose_format, _display, _quote, _text, _unique_headers
from evolving_agent.xlsx import XlsxError, read_xlsx

_MAX_COLUMNS = 200
_MAX_ROWS_LOADED = 100_000
_MAX_CELLS_LOADED = 2_000_000
_MAX_VM_STEPS = 2_000_000


def query_data(data: bytes, filename: str, query: str, *, format_name: str = "auto", max_rows: int = 100) -> str:
    """Run one bounded, read-only SQLite query over a common dataset.

    CSV, TSV, JSON, and JSONL inputs become a table named ``data``. SQLite
    inputs retain their original tables and views. The SQL authorizer and VM
    progress handler make this safer than asking the model to execute a script.
    """
    if not isinstance(query, str) or not query.strip():
        raise DataError("query must be a non-blank SQL statement.")
    if len(query) > 20_000:
        raise DataError("query is too long (maximum 20,000 characters).")
    if max_rows < 1 or max_rows > 200:
        raise DataError("max_rows must be from 1 to 200.")
    chosen = _choose_format(filename, format_name, data)
    connection = sqlite3.connect(":memory:")
    try:
        if hasattr(connection, "setlimit"):
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2_000_000)
            connection.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 20_000)
        if chosen == "sqlite":
            if not data.startswith(b"SQLite format 3\x00"):
                raise DataError("The file does not have a valid SQLite header.")
            connection.deserialize(data)
        elif chosen in {"csv", "tsv"}:
            names, rows = _delimited_rows(data, chosen)
            _create_table(connection, names, rows)
        elif chosen in {"json", "jsonl"}:
            names, rows = _json_rows(data, chosen)
            _create_table(connection, names, rows)
        elif chosen == "xlsx":
            _load_workbook(connection, data)
        else:
            raise DataError(f"Unsupported query format {chosen!r}.")

        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(_authorizer)
        operations = 0

        def progress() -> int:
            nonlocal operations
            operations += 1_000
            return int(operations > _MAX_VM_STEPS)

        connection.set_progress_handler(progress, 1_000)
        try:
            cursor = connection.execute(query)
            if cursor.description is None:
                raise DataError("The SQL statement did not produce a result set.")
            names = [str(item[0]) for item in cursor.description]
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.DatabaseError as bad:
            message = str(bad)
            if "not authorized" in message.lower():
                raise DataError("Only read-only SELECT queries are allowed.") from bad
            if "interrupted" in message.lower():
                raise DataError("The query exceeded the computation limit; simplify it.") from bad
            raise DataError(f"The SQL query failed: {message}") from bad
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        lines = [f"Format: {chosen.upper()}; query result columns: {len(names)}", " | ".join(names)]
        lines.extend(" | ".join(_display(value) for value in row) for row in rows)
        if not rows:
            lines.append("(no rows)")
        if truncated:
            lines.append(f"[result truncated after {max_rows} rows; refine the query or raise max_rows]")
        return "\n".join(lines)
    except DataError:
        raise
    except XlsxError as bad:
        raise DataError(f"The XLSX workbook is malformed or unsupported: {bad}") from bad
    except (csv.Error, UnicodeError, json.JSONDecodeError, sqlite3.Error, ValueError) as bad:
        raise DataError(f"The {chosen} data is malformed or unsupported: {bad}") from bad
    finally:
        connection.close()


def _delimited_rows(data: bytes, kind: str) -> tuple[list[str], list[list[Any]]]:
    text = _text(data)
    if kind == "tsv":
        dialect: csv.Dialect | str = "excel-tab"
    else:
        try:
            dialect = csv.Sniffer().sniff(text[:65_536], delimiters=",;|\t")
        except csv.Error:
            dialect = "excel"
    reader = csv.reader(io.StringIO(text, newline=""), dialect)
    try:
        names = _unique_headers(next(reader))
    except StopIteration as empty:
        raise DataError("The delimited file is empty.") from empty
    if not names or len(names) > _MAX_COLUMNS:
        raise DataError(f"Delimited data must have 1 to {_MAX_COLUMNS} columns.")
    rows: list[list[Any]] = []
    for row in reader:
        if len(rows) >= _MAX_ROWS_LOADED:
            raise DataError(f"Query input exceeds {_MAX_ROWS_LOADED} rows.")
        rows.append([_scalar(value) for value in (row + [""] * len(names))[:len(names)]])
    return names, rows


def _json_rows(data: bytes, kind: str) -> tuple[list[str], list[list[Any]]]:
    text = _text(data)
    if kind == "jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        records = parsed if isinstance(parsed, list) else [parsed]
    if len(records) > _MAX_ROWS_LOADED:
        raise DataError(f"Query input exceeds {_MAX_ROWS_LOADED} records.")
    if all(isinstance(record, dict) for record in records):
        names: list[str] = []
        seen: set[str] = set()
        for record in records:
            for key in record:
                name = str(key)
                if name not in seen:
                    seen.add(name)
                    names.append(name)
                if len(names) > _MAX_COLUMNS:
                    raise DataError(f"JSON data has more than {_MAX_COLUMNS} fields.")
        names = names or ["value"]
        rows = [[_value(record.get(name)) for name in names] for record in records]
    else:
        names = ["value"]
        rows = [[_value(record)] for record in records]
    return names, rows


def _scalar(value: str) -> Any:
    stripped = value.strip()
    if not stripped:
        return None
    lowered = stripped.lower()
    if lowered in {"true", "false"}:
        return int(lowered == "true")
    # Keep identifiers such as 001 as text while making ordinary measures numeric.
    if not (len(stripped) > 1 and stripped[0] == "0" and stripped[1].isdigit()):
        try:
            return int(stripped)
        except ValueError:
            try:
                number = float(stripped)
                if math.isfinite(number):
                    return number
            except ValueError:
                pass
    return value


def _value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bytes)):
        return value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _load_workbook(connection: sqlite3.Connection, data: bytes) -> None:
    """Expose each worksheet as a SQLite table named after its visible tab."""
    seen: set[str] = set()
    total_cells = 0
    for sheet in read_xlsx(data):
        key = sheet.name.casefold()
        if key in seen:
            raise DataError(f"Worksheet titles collide case-insensitively: {sheet.name!r}.")
        seen.add(key)
        if sheet.rows:
            width = max(len(row) for row in sheet.rows)
            header = list(sheet.rows[0]) + [None] * (width - len(sheet.rows[0]))
            names = _unique_headers(["" if item is None else str(item) for item in header])
            rows = [(list(row) + [None] * width)[:width] for row in sheet.rows[1:]]
        else:
            names, rows = ["column_1"], []
        total_cells += len(names) * len(rows)
        if len(rows) > _MAX_ROWS_LOADED or total_cells > _MAX_CELLS_LOADED:
            raise DataError("XLSX query input exceeds the row or cell loading limit.")
        _create_table(connection, names, rows, table=sheet.name)


def _create_table(
    connection: sqlite3.Connection,
    names: list[str],
    rows: list[list[Any]],
    *,
    table: str = "data",
) -> None:
    if len(rows) * len(names) > _MAX_CELLS_LOADED:
        raise DataError(f"Query input exceeds {_MAX_CELLS_LOADED} cells.")
    columns = ", ".join(_quote(name) for name in names)
    connection.execute(f"CREATE TABLE {_quote(table)} ({columns})")
    if rows:
        placeholders = ",".join("?" for _ in names)
        connection.executemany(f"INSERT INTO {_quote(table)} VALUES ({placeholders})", rows)


_DENIED_ACTIONS = frozenset(
    getattr(sqlite3, name) for name in (
        "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE", "SQLITE_CREATE_TEMP_TRIGGER", "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TRIGGER", "SQLITE_CREATE_VIEW", "SQLITE_DELETE", "SQLITE_DROP_INDEX",
        "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_INDEX", "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_TRIGGER", "SQLITE_DROP_TEMP_VIEW", "SQLITE_DROP_TRIGGER",
        "SQLITE_DROP_VIEW", "SQLITE_INSERT", "SQLITE_PRAGMA", "SQLITE_UPDATE",
        "SQLITE_ATTACH", "SQLITE_DETACH", "SQLITE_ALTER_TABLE", "SQLITE_REINDEX",
        "SQLITE_ANALYZE", "SQLITE_TRANSACTION", "SQLITE_SAVEPOINT",
    ) if hasattr(sqlite3, name)
)


def _authorizer(action: int, argument1: str | None, argument2: str | None,
                database: str | None, source: str | None) -> int:
    if action in _DENIED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (argument2 or "").lower() in {
        "load_extension", "readfile", "writefile", "randomblob", "zeroblob",
    }:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK
