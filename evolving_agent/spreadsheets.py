"""Safe, bounded structural inspection of Excel workbooks.

``read_document`` can flatten a workbook into text, but large sheets are much easier
to reason about as rectangular, paged data.  This module reads XLSX's ZIP/XML
parts without importing or executing workbook content and preserves blank cells,
row/column coordinates, cached formula results, dates, and merged ranges.
"""

from __future__ import annotations

import datetime as _datetime
import io
import posixpath
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET


class SpreadsheetError(Exception):
    """A workbook is invalid, unsupported, encrypted, or outside safety bounds."""


_MAX_MEMBERS = 2_000
_MAX_MEMBER_BYTES = 8_000_000
_MAX_EXPANDED_BYTES = 32_000_000
_MAX_CELL_TEXT = 1_000
_MAX_COLUMNS = 50
_MAX_ROWS = 100
_CELL = re.compile(r"^([A-Za-z]{1,3})([1-9][0-9]*)$")
_BUILTIN_DATE_STYLES = frozenset(range(14, 23)) | frozenset(range(27, 37)) | frozenset(range(45, 48)) | frozenset(range(50, 59))


@dataclass(frozen=True)
class _Sheet:
    name: str
    path: str


def inspect_spreadsheet(
    data: bytes,
    filename: str,
    *,
    sheet: str | None = None,
    start_row: int = 1,
    max_rows: int = 20,
    start_column: int = 1,
    max_columns: int = 12,
    formulas: bool = True,
) -> str:
    """List workbook sheets or render one bounded rectangular window."""
    if PurePosixPath(filename.lower()).suffix not in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        raise SpreadsheetError("Spreadsheet inspection supports XLSX-family workbooks (.xlsx, .xlsm, .xltx, .xltm).")
    if start_row < 1 or not 1 <= max_rows <= _MAX_ROWS:
        raise SpreadsheetError(f"start_row must be positive and max_rows must be 1 to {_MAX_ROWS}.")
    if start_column < 1 or not 1 <= max_columns <= _MAX_COLUMNS:
        raise SpreadsheetError(f"start_column must be positive and max_columns must be 1 to {_MAX_COLUMNS}.")

    members = _read_package(data)
    sheets, date_1904 = _workbook(members)
    if not sheets:
        raise SpreadsheetError("The workbook contains no readable worksheets.")
    if sheet is None:
        lines = [f"Workbook: {filename}", f"Sheets: {len(sheets)}"]
        for index, item in enumerate(sheets, 1):
            root = _xml(members, item.path)
            dimension = next((node.attrib.get("ref", "") for node in root.iter() if _local(node.tag) == "dimension"), "")
            lines.append(f"- {index}: {item.name}" + (f" (used range {dimension})" if dimension else ""))
        lines.append("Supply sheet by name or 1-based index to preview cells.")
        return "\n".join(lines)

    selected = _select_sheet(sheets, sheet)
    root = _xml(members, selected.path)
    shared = _shared_strings(members)
    date_styles = _date_styles(members)
    row_end = start_row + max_rows - 1
    column_end = start_column + max_columns - 1
    values: dict[tuple[int, int], str] = {}
    highest_row = 0
    highest_column = 0
    for node in root.iter():
        if _local(node.tag) != "c":
            continue
        reference = node.attrib.get("r", "")
        parsed = _coordinate(reference)
        if parsed is None:
            continue
        row, column = parsed
        highest_row = max(highest_row, row)
        highest_column = max(highest_column, column)
        if start_row <= row <= row_end and start_column <= column <= column_end:
            values[(row, column)] = _cell_value(
                node, shared, date_styles, date_1904, formulas
            )

    headers = [_column_name(column) for column in range(start_column, column_end + 1)]
    lines = [
        f"Workbook: {filename}",
        f"Sheet: {selected.name}",
        f"Window: {_column_name(start_column)}{start_row}:{_column_name(column_end)}{row_end}",
        "row\t" + "\t".join(headers),
    ]
    last_nonempty = start_row - 1
    rendered_rows: list[str] = []
    for row in range(start_row, row_end + 1):
        cells = [values.get((row, column), "") for column in range(start_column, column_end + 1)]
        if any(cells):
            last_nonempty = row
        rendered_rows.append(str(row) + "\t" + "\t".join(_tab_safe(value) for value in cells))
    # Preserve rectangular position but avoid printing dozens of trailing blank rows
    # beyond the sheet's known extent.
    count = max(0, min(len(rendered_rows), max(highest_row, last_nonempty) - start_row + 1))
    lines.extend(rendered_rows[:count] or ["(no cells in requested window)"])

    merges = [node.attrib.get("ref", "") for node in root.iter() if _local(node.tag) == "mergeCell"]
    visible_merges = [item for item in merges if _range_intersects(item, start_row, row_end, start_column, column_end)]
    if visible_merges:
        lines.append("Merged ranges intersecting window: " + ", ".join(visible_merges[:100]))
    if highest_row > row_end:
        lines.append(f"[more rows: call again with start_row={row_end + 1}]")
    if highest_column > column_end:
        lines.append(f"[more columns: call again with start_column={column_end + 1}]")
    return "\n".join(lines)


def _read_package(data: bytes) -> dict[str, bytes]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError) as bad:
        raise SpreadsheetError(f"The file is not a valid XLSX ZIP package: {bad}") from bad
    if len(infos) > _MAX_MEMBERS:
        raise SpreadsheetError("The workbook has too many package members.")
    result: dict[str, bytes] = {}
    expanded = 0
    for info in infos:
        if info.is_dir():
            continue
        if info.flag_bits & 1:
            raise SpreadsheetError("Encrypted workbook members are not supported.")
        if info.file_size > _MAX_MEMBER_BYTES:
            raise SpreadsheetError(f"Workbook member {info.filename!r} is too large.")
        expanded += info.file_size
        if expanded > _MAX_EXPANDED_BYTES:
            raise SpreadsheetError("The workbook expands beyond the 32 MB safety limit.")
        try:
            with archive.open(info) as member:
                content = member.read(_MAX_MEMBER_BYTES + 1)
        except (OSError, RuntimeError, zipfile.BadZipFile) as bad:
            raise SpreadsheetError(f"Cannot read workbook member {info.filename!r}: {bad}") from bad
        if len(content) > _MAX_MEMBER_BYTES:
            raise SpreadsheetError(f"Workbook member {info.filename!r} exceeded its limit.")
        normalized = posixpath.normpath(info.filename.replace("\\", "/")).lstrip("/")
        if normalized.startswith("../") or normalized in result:
            raise SpreadsheetError("The workbook contains unsafe or duplicate member paths.")
        result[normalized] = content
    return result


def _xml(members: dict[str, bytes], path: str) -> ET.Element:
    data = members.get(path)
    if data is None:
        raise SpreadsheetError(f"The workbook is missing required part {path!r}.")
    try:
        return ET.fromstring(data)
    except (ET.ParseError, ValueError) as bad:
        raise SpreadsheetError(f"Workbook part {path!r} contains malformed XML: {bad}") from bad


def _workbook(members: dict[str, bytes]) -> tuple[list[_Sheet], bool]:
    root = _xml(members, "xl/workbook.xml")
    relationships: dict[str, str] = {}
    rel_path = "xl/_rels/workbook.xml.rels"
    if rel_path in members:
        for node in _xml(members, rel_path):
            identifier = node.attrib.get("Id", "")
            target = node.attrib.get("Target", "")
            if identifier and target and node.attrib.get("TargetMode") != "External":
                path = posixpath.normpath(posixpath.join("xl", target)).lstrip("/")
                if not path.startswith("../"):
                    relationships[identifier] = path
    sheets: list[_Sheet] = []
    for index, node in enumerate((n for n in root.iter() if _local(n.tag) == "sheet"), 1):
        name = node.attrib.get("name") or f"Sheet {index}"
        rel_id = next((value for key, value in node.attrib.items() if _local(key) == "id"), "")
        path = relationships.get(rel_id, f"xl/worksheets/sheet{index}.xml")
        if path in members:
            sheets.append(_Sheet(name, path))
    properties = next((n for n in root.iter() if _local(n.tag) == "workbookPr"), None)
    date_1904 = properties is not None and properties.attrib.get("date1904", "0").lower() in {"1", "true"}
    return sheets, date_1904


def _shared_strings(members: dict[str, bytes]) -> list[str]:
    if "xl/sharedStrings.xml" not in members:
        return []
    root = _xml(members, "xl/sharedStrings.xml")
    return ["".join(node.text or "" for node in item.iter() if _local(node.tag) == "t") for item in root if _local(item.tag) == "si"]


def _date_styles(members: dict[str, bytes]) -> set[int]:
    if "xl/styles.xml" not in members:
        return set()
    root = _xml(members, "xl/styles.xml")
    custom: dict[int, str] = {}
    cell_formats: list[int] = []
    for node in root.iter():
        kind = _local(node.tag)
        if kind == "numFmt":
            try:
                custom[int(node.attrib["numFmtId"])] = node.attrib.get("formatCode", "")
            except (KeyError, ValueError):
                pass
        elif kind == "cellXfs":
            for child in node:
                try:
                    cell_formats.append(int(child.attrib.get("numFmtId", "0")))
                except ValueError:
                    cell_formats.append(0)
    result: set[int] = set()
    for style_index, format_id in enumerate(cell_formats):
        code = custom.get(format_id, "")
        # Remove quoted literals, escaped characters, and bracketed colors/conditions.
        cleaned = re.sub(r'"[^"]*"|\\.|\[[^]]*\]', "", code).lower()
        if format_id in _BUILTIN_DATE_STYLES or re.search(r"[ymdhis]", cleaned):
            result.add(style_index)
    return result


def _cell_value(node: ET.Element, shared: list[str], date_styles: set[int], date_1904: bool, formulas: bool) -> str:
    kind = node.attrib.get("t", "n")
    raw = next((child.text or "" for child in node if _local(child.tag) == "v"), "")
    formula = next((child.text or "" for child in node if _local(child.tag) == "f"), "")
    if kind == "inlineStr":
        value = "".join(child.text or "" for child in node.iter() if _local(child.tag) == "t")
    elif kind == "s" and raw:
        try:
            value = shared[int(raw)]
        except (ValueError, IndexError):
            value = f"[invalid shared string {raw}]"
    elif kind == "b":
        value = "TRUE" if raw == "1" else "FALSE"
    elif kind == "e":
        value = f"[error {raw}]"
    else:
        value = raw
        try:
            style = int(node.attrib.get("s", "0"))
        except ValueError:
            style = 0
        if raw and style in date_styles:
            value = _excel_date(raw, date_1904)
    value = _clip(value)
    if formula and formulas:
        return _clip("=" + formula) + (" => " + value if value else "")
    return value


def _excel_date(raw: str, date_1904: bool) -> str:
    try:
        serial = float(raw)
        origin = _datetime.datetime(1904, 1, 1) if date_1904 else _datetime.datetime(1899, 12, 30)
        value = origin + _datetime.timedelta(days=serial)
    except (ValueError, OverflowError):
        return raw
    if value.time() == _datetime.time():
        return value.date().isoformat()
    return value.isoformat(sep=" ", timespec="seconds")


def _select_sheet(sheets: list[_Sheet], requested: str) -> _Sheet:
    text = requested.strip()
    if not text:
        raise SpreadsheetError("sheet must be a non-blank name or 1-based index.")
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(sheets):
            return sheets[index - 1]
    exact = next((item for item in sheets if item.name == text), None)
    if exact is not None:
        return exact
    folded = [item for item in sheets if item.name.casefold() == text.casefold()]
    if len(folded) == 1:
        return folded[0]
    raise SpreadsheetError(f"No sheet {requested!r}; available: " + ", ".join(item.name for item in sheets))


def _coordinate(reference: str) -> tuple[int, int] | None:
    match = _CELL.fullmatch(reference.replace("$", ""))
    if not match:
        return None
    column = 0
    for character in match.group(1).upper():
        column = column * 26 + ord(character) - 64
    return int(match.group(2)), column


def _column_name(column: int) -> str:
    if column < 1 or column > 16_384:
        raise SpreadsheetError("start_column and its window must not exceed Excel column XFD.")
    output = ""
    while column:
        column, remainder = divmod(column - 1, 26)
        output = chr(65 + remainder) + output
    return output


def _range_intersects(reference: str, row_start: int, row_end: int, column_start: int, column_end: int) -> bool:
    parts = reference.split(":", 1)
    first = _coordinate(parts[0])
    last = _coordinate(parts[-1])
    if first is None or last is None:
        return False
    return not (last[0] < row_start or first[0] > row_end or last[1] < column_start or first[1] > column_end)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clip(value: str) -> str:
    if len(value) <= _MAX_CELL_TEXT:
        return value
    return value[:_MAX_CELL_TEXT] + "…"


def _tab_safe(value: str) -> str:
    return value.replace("\t", "\\t").replace("\r", "\\r").replace("\n", "\\n")
