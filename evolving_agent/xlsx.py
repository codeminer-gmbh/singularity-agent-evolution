"""Dependency-free, bounded XLSX worksheet reader for data tools.

Unlike the document extractor, this preserves the workbook's rectangular row/column
structure so worksheets can be profiled and loaded into SQLite.  It intentionally
uses cached formula results: evaluating arbitrary spreadsheet formulas is outside
the safety and dependency budget of the agent.
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from xml.etree import ElementTree as ET


class XlsxError(Exception):
    pass


@dataclass(frozen=True)
class Worksheet:
    name: str
    rows: list[list[Any]]


_MAX_MEMBERS = 10_000
_MAX_XML_BYTES = 32_000_000
_MAX_TOTAL_XML_BYTES = 96_000_000
_MAX_ROWS = 100_001  # header plus 100,000 data rows
_MAX_COLUMNS = 200
_MAX_CELLS = 2_000_000
_CELL_REF = re.compile(r"([A-Za-z]+)([1-9][0-9]*)$")


def read_xlsx(data: bytes) -> list[Worksheet]:
    """Parse worksheet values from an XLSX archive under explicit resource limits."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError) as bad:
        raise XlsxError(f"Invalid XLSX ZIP archive: {bad}") from bad
    with archive:
        infos = archive.infolist()
        if len(infos) > _MAX_MEMBERS:
            raise XlsxError(f"Workbook has more than {_MAX_MEMBERS} archive members.")
        total = sum(item.file_size for item in infos)
        if total > _MAX_TOTAL_XML_BYTES:
            raise XlsxError("Workbook's expanded content exceeds the 96 MB safety limit.")
        for item in infos:
            if item.flag_bits & 1:
                raise XlsxError("Encrypted XLSX members are not supported.")
            if item.file_size > _MAX_XML_BYTES:
                raise XlsxError(f"Workbook member {item.filename!r} exceeds 32 MB.")
        names = set(archive.namelist())
        workbook_name = "xl/workbook.xml"
        if workbook_name not in names:
            raise XlsxError("Workbook is missing xl/workbook.xml.")
        shared = _shared_strings(archive, names)
        date_styles, date_1904 = _date_styles(archive, names)
        sheet_specs = _sheet_specs(archive, names)
        output: list[Worksheet] = []
        cells = 0
        for title, member in sheet_specs:
            if member not in names:
                raise XlsxError(f"Worksheet {title!r} refers to missing member {member!r}.")
            rows, used = _worksheet(archive.read(member), shared, date_styles, date_1904)
            cells += used
            if cells > _MAX_CELLS:
                raise XlsxError(f"Workbook exceeds the {_MAX_CELLS:,}-cell safety limit.")
            output.append(Worksheet(title, rows))
        if not output:
            raise XlsxError("Workbook contains no readable worksheets.")
        return output


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml(source: bytes, label: str) -> ET.Element:
    # XLSX XML never needs document types; reject entity-expansion payloads.
    if re.search(br"<!\s*(?:doctype|entity)\b", source, re.IGNORECASE):
        raise XlsxError(f"{label} contains a prohibited XML document type or entity.")
    try:
        return ET.fromstring(source)
    except ET.ParseError as bad:
        raise XlsxError(f"Malformed {label}: {bad}") from bad


def _shared_strings(archive: zipfile.ZipFile, names: set[str]) -> list[str]:
    member = "xl/sharedStrings.xml"
    if member not in names:
        return []
    root = _xml(archive.read(member), "shared strings XML")
    return ["".join(node.text or "" for node in item.iter() if _local(node.tag) == "t")
            for item in root if _local(item.tag) == "si"]


def _date_styles(archive: zipfile.ZipFile, names: set[str]) -> tuple[set[int], bool]:
    workbook = _xml(archive.read("xl/workbook.xml"), "workbook XML")
    properties = next((node for node in workbook.iter() if _local(node.tag) == "workbookPr"), None)
    date_1904 = properties is not None and properties.attrib.get("date1904", "").lower() in {"1", "true"}
    if "xl/styles.xml" not in names:
        return set(), date_1904
    root = _xml(archive.read("xl/styles.xml"), "styles XML")
    custom: dict[int, str] = {}
    for node in root.iter():
        if _local(node.tag) == "numFmt":
            try:
                custom[int(node.attrib.get("numFmtId", ""))] = node.attrib.get("formatCode", "")
            except ValueError:
                continue
    date_ids = set(range(14, 23)) | set(range(27, 37)) | set(range(45, 48)) | set(range(50, 59))
    for identifier, code in custom.items():
        normalized = re.sub(r'"[^"]*"|\\.|\[[^]]*\]', "", code).lower()
        if re.search(r"(?<![a-z])[ymdhs]+(?![a-z])", normalized):
            date_ids.add(identifier)
    styles: set[int] = set()
    cell_xfs = next((node for node in root.iter() if _local(node.tag) == "cellXfs"), None)
    if cell_xfs is not None:
        for index, node in enumerate(cell_xfs):
            try:
                if int(node.attrib.get("numFmtId", "0")) in date_ids:
                    styles.add(index)
            except ValueError:
                pass
    return styles, date_1904


def _sheet_specs(archive: zipfile.ZipFile, names: set[str]) -> list[tuple[str, str]]:
    root = _xml(archive.read("xl/workbook.xml"), "workbook XML")
    relationships: dict[str, str] = {}
    rel_name = "xl/_rels/workbook.xml.rels"
    if rel_name in names:
        rel_root = _xml(archive.read(rel_name), "workbook relationships XML")
        for node in rel_root:
            identifier = node.attrib.get("Id", "")
            target = node.attrib.get("Target", "")
            if identifier and target:
                target = target.replace("\\", "/")
                while target.startswith("../"):
                    target = target[3:]
                if target.startswith("/xl/"):
                    target = target[1:]
                relationships[identifier] = target if target.startswith("xl/") else "xl/" + target.lstrip("/")
    specs: list[tuple[str, str]] = []
    fallback = 1
    for node in root.iter():
        if _local(node.tag) != "sheet":
            continue
        title = node.attrib.get("name", "").strip() or f"Sheet {fallback}"
        rid = next((value for key, value in node.attrib.items() if _local(key) == "id"), "")
        member = relationships.get(rid)
        if not member:
            member = f"xl/worksheets/sheet{fallback}.xml"
        # Relationship targets may include harmless dot segments.
        parts: list[str] = []
        for part in member.split("/"):
            if part in {"", "."}:
                continue
            if part == "..":
                if parts:
                    parts.pop()
            else:
                parts.append(part)
        member = "/".join(parts)
        if not member.startswith("xl/worksheets/"):
            raise XlsxError(f"Worksheet {title!r} has an unsupported relationship target.")
        specs.append((title, member))
        fallback += 1
    return specs


def _column(reference: str) -> tuple[int, int]:
    match = _CELL_REF.fullmatch(reference)
    if not match:
        raise XlsxError(f"Invalid worksheet cell reference {reference!r}.")
    column = 0
    for char in match.group(1).upper():
        column = column * 26 + ord(char) - 64
    return column - 1, int(match.group(2)) - 1


def _worksheet(
    source: bytes, shared: list[str], date_styles: set[int], date_1904: bool
) -> tuple[list[list[Any]], int]:
    root = _xml(source, "worksheet XML")
    sparse: dict[int, dict[int, Any]] = {}
    used = 0
    for cell in (node for node in root.iter() if _local(node.tag) == "c"):
        reference = cell.attrib.get("r", "")
        column, row = _column(reference)
        if row >= _MAX_ROWS:
            raise XlsxError(f"Worksheet exceeds {_MAX_ROWS:,} rows including its header.")
        if column >= _MAX_COLUMNS:
            raise XlsxError(f"Worksheet exceeds {_MAX_COLUMNS} columns.")
        value = _cell_value(cell, shared, date_styles, date_1904)
        sparse.setdefault(row, {})[column] = value
        used += 1
        if used > _MAX_CELLS:
            raise XlsxError(f"Worksheet exceeds the {_MAX_CELLS:,}-cell safety limit.")
    if not sparse:
        return [], 0
    last_row = max(sparse)
    width = max(column for row in sparse.values() for column in row) + 1
    rows = [[sparse.get(index, {}).get(column) for column in range(width)]
            for index in range(last_row + 1)]
    # Trailing entirely blank rows are not meaningful records.
    while rows and not any(value not in {None, ""} for value in rows[-1]):
        rows.pop()
    return rows, used


def _cell_value(
    cell: ET.Element, shared: list[str], date_styles: set[int], date_1904: bool
) -> Any:
    kind = cell.attrib.get("t", "")
    raw = next((node.text or "" for node in cell if _local(node.tag) == "v"), "")
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.iter() if _local(node.tag) == "t")
    if kind == "s":
        try:
            return shared[int(raw)]
        except (ValueError, IndexError) as bad:
            raise XlsxError(f"Invalid shared string index {raw!r}.") from bad
    if kind == "b":
        return raw == "1"
    if kind in {"str", "e"}:
        return raw
    if raw == "":
        return None
    try:
        number = float(raw)
        if not math.isfinite(number):
            raise XlsxError(f"Non-finite numeric cell value {raw!r} is not supported.")
        try:
            is_date = int(cell.attrib.get("s", "-1")) in date_styles
        except ValueError:
            is_date = False
        if is_date:
            epoch = datetime(1904, 1, 1) if date_1904 else datetime(1899, 12, 30)
            try:
                value = epoch + timedelta(days=number)
            except OverflowError as bad:
                raise XlsxError(f"Date serial {raw!r} is outside the supported range.") from bad
            if value.time().isoformat() == "00:00:00":
                return value.date().isoformat()
            return value.isoformat(sep=" ", timespec="seconds")
        return int(number) if number.is_integer() else number
    except ValueError:
        return raw
