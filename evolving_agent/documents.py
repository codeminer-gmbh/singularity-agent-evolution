"""Bounded, dependency-free text extraction from common document containers.

Office and ebook formats are ZIP packages around XML/HTML.  Parsing those packages
here gives the model access to user-provided documents without requiring binaries or
large third-party libraries in the runtime image.  Every archive dimension is bounded
before decompression to make this safe for untrusted probe workspaces.
"""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET

_MAX_MEMBERS = 2_000
_MAX_MEMBER_BYTES = 8_000_000
_MAX_EXPANDED_BYTES = 32_000_000
_SUPPORTED = ".pdf, .docx, .pptx, .xlsx, .odt, .ods, .odp, .epub, .html, .htm"


class DocumentError(Exception):
    """A document is unsupported, malformed, encrypted, or exceeds safety bounds."""


def extract_document(data: bytes, filename: str) -> str:
    """Extract readable text from a supported document, preserving useful structure."""
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix in {".html", ".htm"}:
        return _html_text(data.decode("utf-8", errors="replace"))
    if suffix == ".pdf":
        # PDF syntax is unrelated to the ZIP/XML package formats below.
        from .pdf import PdfError, extract_pdf
        try:
            return extract_pdf(data, filename)
        except PdfError as malformed:
            raise DocumentError(str(malformed)) from malformed
    if suffix not in {".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp", ".epub"}:
        raise DocumentError(f"Unsupported document type {suffix or '(none)'}. Supported: {_SUPPORTED}.")
    members = _read_zip(data)
    try:
        if suffix == ".docx":
            return _docx(members)
        if suffix == ".pptx":
            return _pptx(members)
        if suffix == ".xlsx":
            return _xlsx(members)
        if suffix in {".odt", ".ods", ".odp"}:
            return _xml_text(_required(members, "content.xml"))
        return _epub(members)
    except (ET.ParseError, UnicodeError, ValueError) as malformed:
        raise DocumentError(f"{filename!r} contains malformed document markup: {malformed}") from malformed


def extract_document_images(data: bytes, filename: str) -> list[tuple[str, bytes]]:
    """Return provider-compatible raster images embedded in a document package.

    This deliberately shares the same bounded ZIP reader as text extraction, so an
    image-inspection request cannot bypass member-count, expansion, encryption, or
    per-member limits.  Ordering is natural (``image2`` before ``image10``) and
    deterministic, which makes the public 1-based selector stable between calls.
    Image signatures and dimensions are validated later by :func:`inspect_raster`;
    extensions here are only a cheap candidate filter.
    """
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix not in {".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp", ".epub"}:
        raise DocumentError(
            "Embedded-image inspection supports DOCX, PPTX, XLSX, "
            "ODT/ODS/ODP, and EPUB packages."
        )
    members = _read_zip(data)
    supported_extensions = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
    # OOXML and OpenDocument reserve predictable media directories. Limiting
    # those formats to their content assets avoids surfacing package preview
    # thumbnails as if they were document figures. EPUB has no required image
    # directory, so it necessarily uses the extension filter package-wide.
    media_prefix = {
        ".docx": "word/media/",
        ".pptx": "ppt/media/",
        ".xlsx": "xl/media/",
        ".odt": "pictures/",
        ".ods": "pictures/",
        ".odp": "pictures/",
    }.get(suffix)
    candidates = [
        (name, payload)
        for name, payload in members.items()
        if PurePosixPath(name.lower()).suffix in supported_extensions
        and (media_prefix is None or name.lower().startswith(media_prefix))
    ]
    candidates.sort(key=lambda item: _natural_name(item[0]))
    return candidates


def _natural_name(name: str) -> tuple[tuple[int, int | str], ...]:
    """Return a total natural-sort key without comparing integers to strings."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", name)
    )


def page_text(text: str, *, start_character: int, max_characters: int) -> str:
    """Return a deterministic character page and enough metadata to request the next."""
    total = len(text)
    if start_character > max(total, 1):
        raise DocumentError(
            f"start_character {start_character} is beyond the extracted text ({total} characters)."
        )
    start = start_character - 1
    end = min(total, start + max_characters)
    body = text[start:end]
    header = f"[characters {start + 1}-{end} of {total}]"
    if end < total:
        header += f" [more: call again with start_character={end + 1}]"
    return f"{header}\n{body}"


def _read_zip(data: bytes) -> dict[str, bytes]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError) as malformed:
        raise DocumentError(f"The file is not a valid document ZIP package: {malformed}") from malformed
    if len(infos) > _MAX_MEMBERS:
        raise DocumentError(f"Document has too many archive members ({len(infos)} > {_MAX_MEMBERS}).")
    expanded = 0
    result: dict[str, bytes] = {}
    for info in infos:
        if info.is_dir():
            continue
        if info.flag_bits & 1:
            raise DocumentError("Encrypted document members are not supported.")
        if info.file_size > _MAX_MEMBER_BYTES:
            raise DocumentError(f"Document member {info.filename!r} is too large.")
        expanded += info.file_size
        if expanded > _MAX_EXPANDED_BYTES:
            raise DocumentError("Document expands beyond the 32 MB safety limit.")
        try:
            # Bound the read itself rather than trusting attacker-controlled ZIP
            # metadata to describe the true decompressed size.
            with archive.open(info) as member:
                payload = member.read(_MAX_MEMBER_BYTES + 1)
        except (OSError, RuntimeError, zipfile.BadZipFile) as malformed:
            raise DocumentError(f"Could not decompress {info.filename!r}: {malformed}") from malformed
        if len(payload) > _MAX_MEMBER_BYTES:
            raise DocumentError(f"Document member {info.filename!r} is too large.")
        if len(payload) != info.file_size:
            raise DocumentError(f"Document member {info.filename!r} has an inconsistent size.")
        result[info.filename.replace("\\", "/")] = payload
    return result


def _required(members: dict[str, bytes], name: str) -> bytes:
    try:
        return members[name]
    except KeyError as missing:
        raise DocumentError(f"Document package is missing {name!r}.") from missing


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(data: bytes) -> str:
    root = ET.fromstring(data)
    chunks: list[str] = []

    def walk(node: ET.Element) -> None:
        name = _local(node.tag)
        if name in {"t", "span", "p"} and node.text:
            chunks.append(node.text)
        elif name == "tab":
            chunks.append("\t")
        elif name in {"br", "line-break"}:
            chunks.append("\n")
        for child in node:
            walk(child)
            if child.tail and name in {"p", "span", "t"}:
                chunks.append(child.tail)
        if name in {"p", "tr", "table-row"}:
            chunks.append("\n")

    walk(root)
    return _clean("".join(chunks))


def _docx(members: dict[str, bytes]) -> str:
    sections = [_xml_text(_required(members, "word/document.xml"))]
    extras = sorted(
        name for name in members
        if re.fullmatch(r"word/(?:header|footer|footnotes|endnotes)\d*\.xml", name)
    )
    for name in extras:
        text = _xml_text(members[name])
        if text:
            sections.append(f"\n[{PurePosixPath(name).stem}]\n{text}")
    return _clean("\n".join(sections))


def _numbered(name: str) -> tuple[int, str]:
    match = re.search(r"(\d+)(?=\.xml$)", name)
    return (int(match.group(1)) if match else 0, name)


def _pptx(members: dict[str, bytes]) -> str:
    slides = sorted(
        (name for name in members if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
        key=_numbered,
    )
    if not slides:
        raise DocumentError("Presentation contains no slides.")
    output: list[str] = []
    for number, name in enumerate(slides, 1):
        output.append(f"[Slide {number}]\n{_xml_text(members[name])}")
        notes_name = f"ppt/notesSlides/notesSlide{number}.xml"
        if notes_name in members:
            notes = _xml_text(members[notes_name])
            if notes:
                output.append(f"[Slide {number} notes]\n{notes}")
    return _clean("\n\n".join(output))


def _xlsx(members: dict[str, bytes]) -> str:
    shared: list[str] = []
    if "xl/sharedStrings.xml" in members:
        root = ET.fromstring(members["xl/sharedStrings.xml"])
        for item in root:
            shared.append("".join(node.text or "" for node in item.iter() if _local(node.tag) == "t"))
    names: list[str] = []
    if "xl/workbook.xml" in members:
        root = ET.fromstring(members["xl/workbook.xml"])
        names = [node.attrib.get("name", "") for node in root.iter() if _local(node.tag) == "sheet"]
    sheets = sorted(
        (name for name in members if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
        key=_numbered,
    )
    if not sheets:
        raise DocumentError("Workbook contains no worksheets.")
    output: list[str] = []
    for index, filename in enumerate(sheets):
        title = names[index] if index < len(names) and names[index] else f"Sheet {index + 1}"
        output.append(f"[Sheet: {title}]")
        root = ET.fromstring(members[filename])
        for cell in (node for node in root.iter() if _local(node.tag) == "c"):
            reference = cell.attrib.get("r", "cell")
            kind = cell.attrib.get("t")
            value = next((n.text or "" for n in cell if _local(n.tag) == "v"), "")
            formula = next((n.text or "" for n in cell if _local(n.tag) == "f"), "")
            if kind == "s" and value:
                try:
                    value = shared[int(value)]
                except (ValueError, IndexError):
                    value = f"[invalid shared string {value}]"
            elif kind == "inlineStr":
                value = "".join(n.text or "" for n in cell.iter() if _local(n.tag) == "t")
            if formula:
                value = f"={formula}" + (f" -> {value}" if value else "")
            if value:
                output.append(f"{reference}: {value}")
    return _clean("\n".join(output))


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag in {"script", "style", "svg"}:
            self.hidden += 1
        elif tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "svg"} and self.hidden:
            self.hidden -= 1
        elif tag in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _html_text(source: str) -> str:
    parser = _HTMLText()
    parser.feed(source)
    return _clean("".join(parser.parts))


def _epub(members: dict[str, bytes]) -> str:
    """Extract EPUB pages in declared spine order, with a tolerant fallback."""
    pages: list[str] = []
    container = members.get("META-INF/container.xml")
    if container:
        container_root = ET.fromstring(container)
        rootfile = next(
            (node.attrib.get("full-path") for node in container_root.iter()
             if _local(node.tag) == "rootfile" and node.attrib.get("full-path")),
            None,
        )
        if rootfile and rootfile in members:
            package = ET.fromstring(members[rootfile])
            manifest = {
                node.attrib.get("id", ""): node.attrib.get("href", "")
                for node in package.iter() if _local(node.tag) == "item"
            }
            base = posixpath.dirname(rootfile)
            for node in package.iter():
                if _local(node.tag) != "itemref":
                    continue
                href = manifest.get(node.attrib.get("idref", ""), "")
                name = posixpath.normpath(posixpath.join(base, href))
                if name in members and PurePosixPath(name).suffix.lower() in {
                    ".xhtml", ".html", ".htm"
                }:
                    pages.append(name)
    if not pages:
        pages = sorted(
            name for name in members
            if PurePosixPath(name).suffix.lower() in {".xhtml", ".html", ".htm"}
            and not name.upper().startswith("META-INF/")
        )
    if not pages:
        raise DocumentError("EPUB contains no HTML reading content.")
    sections = [
        _html_text(members[name].decode("utf-8", errors="replace"))
        for name in pages
    ]
    return _clean("\n\n".join(section for section in sections if section))


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
