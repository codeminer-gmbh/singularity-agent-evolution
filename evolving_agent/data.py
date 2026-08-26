"""Bounded, dependency-free inspection of common structured data files.

The model can always write an ad-hoc Python script, but discovering a dataset should
not require executing workspace content or spending a command round trip. This module
gives CSV/TSV, JSON/JSONL, SQLite, and Excel workbook files one predictable,
read-only preview surface with useful schema and column summaries.
"""

from __future__ import annotations

import csv
import io
import json
import math
import posixpath
import re
import sqlite3
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import PurePosixPath
from typing import Any, Sequence
from xml.etree import ElementTree as ET


class DataError(Exception):
    """Structured data could not be safely recognized or inspected."""


_MAX_COLUMNS = 200
_MAX_SCAN_ROWS = 10_000
_MAX_CELL_CHARACTERS = 500
_MAX_XLSX_MEMBERS = 2_000
_MAX_XLSX_MEMBER_BYTES = 8_000_000
_MAX_XLSX_EXPANDED_BYTES = 32_000_000


def inspect_data(
    data: bytes,
    filename: str,
    *,
    format_name: str = "auto",
    table: str | None = None,
    sheet: str | None = None,
    start_row: int = 1,
    max_rows: int = 20,
) -> str:
    """Return a bounded structural and row preview of a supported dataset."""
    if start_row < 1 or max_rows < 1 or max_rows > 100:
        raise DataError("start_row must be positive and max_rows must be from 1 to 100.")
    chosen = _choose_format(filename, format_name, data)
    try:
        if chosen in {"csv", "tsv"}:
            _reject_selectors(chosen, table, sheet)
            return _inspect_delimited(data, chosen, start_row, max_rows)
        if chosen in {"json", "jsonl"}:
            _reject_selectors(chosen, table, sheet)
            return _inspect_json(data, chosen, start_row, max_rows)
        if chosen == "sqlite":
            if sheet is not None:
                raise DataError("'sheet' is only valid for XLSX data.")
            return _inspect_sqlite(data, table, start_row, max_rows)
        if chosen == "xlsx":
            if table is not None:
                raise DataError("'table' is only valid for SQLite data.")
            return _inspect_xlsx(data, sheet, start_row, max_rows)
    except DataError:
        raise
    except (
        csv.Error, UnicodeError, json.JSONDecodeError, sqlite3.Error, ValueError,
        ET.ParseError, zipfile.BadZipFile,
    ) as bad:
        raise DataError(f"The {chosen} data is malformed or unsupported: {bad}") from bad
    raise DataError(f"Unsupported data format {chosen!r}.")


def _choose_format(filename: str, requested: str, data: bytes) -> str:
    allowed = {"auto", "csv", "tsv", "json", "jsonl", "sqlite", "xlsx"}
    normalized = requested.strip().lower()
    if normalized not in allowed:
        raise DataError(f"format must be one of: {', '.join(sorted(allowed))}.")
    if normalized != "auto":
        return normalized
    suffix = PurePosixPath(filename.lower()).suffix
    by_suffix = {
        ".csv": "csv", ".tsv": "tsv", ".tab": "tsv", ".json": "json",
        ".jsonl": "jsonl", ".ndjson": "jsonl", ".sqlite": "sqlite",
        ".sqlite3": "sqlite", ".db": "sqlite", ".xlsx": "xlsx",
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


def _reject_selectors(kind: str, table: str | None, sheet: str | None) -> None:
    if table is not None or sheet is not None:
        raise DataError(f"'table' and 'sheet' are not valid for {kind.upper()} data.")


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
    if isinstance(value, datetime):
        return "datetime"
    if isinstance(value, date):
        return "date"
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


def _xlsx_members(data: bytes) -> dict[str, bytes]:
    """Read an XLSX package while bounding both declared and actual expansion."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError) as bad:
        raise DataError(f"The file is not a valid XLSX ZIP package: {bad}") from bad
    if len(infos) > _MAX_XLSX_MEMBERS:
        raise DataError(f"XLSX has too many package members ({len(infos)} > {_MAX_XLSX_MEMBERS}).")
    result: dict[str, bytes] = {}
    expanded = 0
    try:
        for info in infos:
            if info.is_dir():
                continue
            name = posixpath.normpath(info.filename.replace("\\", "/")).lstrip("/")
            if name == ".." or name.startswith("../") or name in result:
                raise DataError(f"XLSX has an unsafe or duplicate member name {info.filename!r}.")
            if info.flag_bits & 1:
                raise DataError("Encrypted XLSX members are not supported.")
            if info.file_size > _MAX_XLSX_MEMBER_BYTES:
                raise DataError(f"XLSX member {name!r} is too large.")
            expanded += info.file_size
            if expanded > _MAX_XLSX_EXPANDED_BYTES:
                raise DataError("XLSX expands beyond the 32 MB safety limit.")
            with archive.open(info) as member:
                content = member.read(_MAX_XLSX_MEMBER_BYTES + 1)
            if len(content) > _MAX_XLSX_MEMBER_BYTES:
                raise DataError(f"XLSX member {name!r} exceeds its read limit.")
            result[name] = content
    except (OSError, RuntimeError, zipfile.BadZipFile) as bad:
        raise DataError(f"Could not safely read the XLSX package: {bad}") from bad
    finally:
        archive.close()
    return result


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xlsx_sheet_map(members: dict[str, bytes]) -> list[tuple[str, str]]:
    workbook = members.get("xl/workbook.xml")
    relationships = members.get("xl/_rels/workbook.xml.rels")
    if workbook is None or relationships is None:
        raise DataError("XLSX is missing its workbook or workbook relationships metadata.")
    targets: dict[str, str] = {}
    for relation in ET.fromstring(relationships):
        attrs = {_xml_local(key): value for key, value in relation.attrib.items()}
        if attrs.get("TargetMode", "Internal") == "External":
            continue
        relation_id, target = attrs.get("Id"), attrs.get("Target")
        if not relation_id or not target:
            continue
        normalized = posixpath.normpath(posixpath.join("xl", target.lstrip("/")))
        # Some producers use absolute package paths such as /xl/worksheets/sheet1.xml.
        if target.startswith("/xl/"):
            normalized = posixpath.normpath(target.lstrip("/"))
        if normalized.startswith("../"):
            raise DataError("XLSX workbook contains an unsafe worksheet target.")
        targets[relation_id] = normalized
    sheets: list[tuple[str, str]] = []
    for node in ET.fromstring(workbook).iter():
        if _xml_local(node.tag) != "sheet":
            continue
        attrs = {_xml_local(key): value for key, value in node.attrib.items()}
        name, relation_id = attrs.get("name"), attrs.get("id")
        if name and relation_id in targets and targets[relation_id] in members:
            sheets.append((name, targets[relation_id]))
    if not sheets:
        raise DataError("XLSX contains no readable worksheets.")
    return sheets


def _xlsx_shared_strings(members: dict[str, bytes]) -> list[str]:
    content = members.get("xl/sharedStrings.xml")
    if content is None:
        return []
    result: list[str] = []
    for node in ET.fromstring(content):
        if _xml_local(node.tag) == "si":
            result.append("".join(part.text or "" for part in node.iter() if _xml_local(part.tag) == "t"))
    return result


def _xlsx_column(reference: str, fallback: int) -> int:
    match = re.match(r"^([A-Za-z]+)", reference)
    if not match:
        return fallback
    number = 0
    for character in match.group(1).upper():
        number = number * 26 + ord(character) - 64
        if number > _MAX_COLUMNS:
            break
    return number


def _xlsx_date_styles(members: dict[str, bytes]) -> dict[int, bool]:
    """Return style indexes mapped to whether they represent date-only values."""
    content = members.get("xl/styles.xml")
    if content is None:
        return {}
    root = ET.fromstring(content)
    custom: dict[int, str] = {}
    for node in root.iter():
        if _xml_local(node.tag) == "numFmt":
            try:
                custom[int(node.attrib.get("numFmtId", ""))] = node.attrib.get("formatCode", "")
            except ValueError:
                continue
    built_in_dates = set(range(14, 23)) | set(range(27, 37)) | set(range(45, 48)) | set(range(50, 59))
    styles: dict[int, bool] = {}
    cell_formats = next((node for node in root if _xml_local(node.tag) == "cellXfs"), None)
    if cell_formats is None:
        return styles
    for index, node in enumerate(child for child in cell_formats if _xml_local(child.tag) == "xf"):
        try:
            format_id = int(node.attrib.get("numFmtId", "0"))
        except ValueError:
            continue
        code = custom.get(format_id, "").lower()
        # Remove quoted literals, escaped characters, and color/condition sections.
        semantic = re.sub(r'"[^"]*"|\\.|\[[^]]*\]', "", code)
        is_custom_date = bool(re.search(r"[dy]", semantic))
        if format_id in built_in_dates or is_custom_date:
            has_time = format_id in {18, 19, 20, 21, 22, 45, 46, 47} or bool(re.search(r"[hs]", semantic))
            styles[index] = not has_time
    return styles


def _xlsx_cell(cell: ET.Element, shared: Sequence[str], date_styles: dict[int, bool]) -> Any:
    kind = cell.attrib.get("t", "n")
    formula = next((node.text or "" for node in cell if _xml_local(node.tag) == "f"), "")
    raw = next((node.text or "" for node in cell if _xml_local(node.tag) == "v"), "")
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.iter() if _xml_local(node.tag) == "t") or None
    if kind == "s" and raw:
        try:
            return shared[int(raw)]
        except (ValueError, IndexError) as bad:
            raise DataError(f"XLSX cell has invalid shared-string index {raw!r}.") from bad
    if kind == "b":
        return raw == "1" if raw in {"0", "1"} else raw
    if kind in {"str", "e"}:
        return raw or (f"={formula}" if formula else None)
    if not raw:
        return f"={formula}" if formula else None
    try:
        number = float(raw)
        try:
            style = int(cell.attrib.get("s", "-1"))
        except ValueError:
            style = -1
        if style in date_styles and 0 <= number <= 2_958_465:
            value = datetime(1899, 12, 30) + timedelta(days=number)
            return value.date() if date_styles[style] else value
        return int(number) if number.is_integer() else number
    except (ValueError, OverflowError):
        return raw


def _inspect_xlsx(data: bytes, sheet: str | None, start: int, maximum: int) -> str:
    members = _xlsx_members(data)
    sheets = _xlsx_sheet_map(members)
    if sheet is None:
        lines = ["Format: XLSX", f"Worksheets: {len(sheets)}"]
        lines.extend(f"- {name}" for name, _ in sheets)
        lines.append("Supply sheet to preview rows and column statistics.")
        return "\n".join(lines)
    paths = {name: path for name, path in sheets}
    if sheet not in paths:
        raise DataError(
            f"No worksheet named {sheet!r}; available: {', '.join(name for name, _ in sheets)}."
        )
    root = ET.fromstring(members[paths[sheet]])
    shared = _xlsx_shared_strings(members)
    date_styles = _xlsx_date_styles(members)
    names: list[str] | None = None
    stats: list[_ColumnStats] = []
    preview: list[list[Any]] = []
    total = 0
    truncated_scan = False
    for row_node in (node for node in root.iter() if _xml_local(node.tag) == "row"):
        sparse: dict[int, Any] = {}
        fallback = 1
        for cell in (node for node in row_node if _xml_local(node.tag) == "c"):
            column = _xlsx_column(cell.attrib.get("r", ""), fallback)
            fallback = column + 1
            if column < 1 or column > _MAX_COLUMNS:
                raise DataError(f"Worksheet {sheet!r} uses more than {_MAX_COLUMNS} columns.")
            value = _xlsx_cell(cell, shared, date_styles)
            if value is not None:
                sparse[column] = value
        if not sparse:
            continue
        width = max(sparse)
        values = [sparse.get(index) for index in range(1, width + 1)]
        if names is None:
            names = _unique_headers(["" if value is None else str(value) for value in values])
            stats = [_ColumnStats() for _ in names]
            continue
        if width > len(names):
            additions = _unique_headers([f"column_{index}" for index in range(len(names) + 1, width + 1)])
            # Avoid clashes with genuine header names while retaining stable positional labels.
            used = set(names)
            for candidate in additions:
                base, suffix = candidate, 2
                while candidate in used:
                    candidate = f"{base}_{suffix}"
                    suffix += 1
                names.append(candidate)
                used.add(candidate)
                stats.append(_ColumnStats())
        values.extend([None] * (len(names) - len(values)))
        total += 1
        if total <= _MAX_SCAN_ROWS:
            for value, summary in zip(values, stats):
                summary.add(value)
        else:
            truncated_scan = True
        if start <= total < start + maximum:
            preview.append(values)
    if names is None:
        raise DataError(f"Worksheet {sheet!r} contains no populated rows.")
    # Earlier preview rows may predate discovery of wider columns.
    for row in preview:
        row.extend([None] * (len(names) - len(row)))
    lines = [
        "Format: XLSX",
        f"Worksheet: {sheet}; rows: {total}; columns: {len(names)}"
        + (f"; statistics scan limited to {_MAX_SCAN_ROWS} rows" if truncated_scan else ""),
        "Columns:",
    ]
    lines.extend(f"- {name}: {summary.render()}" for name, summary in zip(names, stats))
    lines.extend(_render_rows(names, preview, start, total))
    return "\n".join(lines)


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
