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
import zlib
import base64
from html.parser import HTMLParser
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET

_MAX_MEMBERS = 2_000
_MAX_MEMBER_BYTES = 8_000_000
_MAX_EXPANDED_BYTES = 32_000_000
_MAX_PDF_CMAP_ENTRIES = 100_000
_SUPPORTED = ".pdf, .docx, .pptx, .xlsx, .odt, .ods, .odp, .epub, .html, .htm"


class DocumentError(Exception):
    """A document is unsupported, malformed, encrypted, or exceeds safety bounds."""


def extract_document(data: bytes, filename: str) -> str:
    """Extract readable text from a supported document, preserving useful structure."""
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix in {".html", ".htm"}:
        return _html_text(data.decode("utf-8", errors="replace"))
    if suffix == ".pdf":
        return _pdf(data, filename)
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


# PDF is the one widespread document format which is not an archive of XML.
# A full renderer is deliberately out of scope (and would add a large native
# dependency), but text PDFs have a pleasantly small interoperable core:
# page content streams and the BT/Tj/TJ text operators.  The extractor below
# handles that core, including the stream filters and string escapes emitted by
# common office and browser PDF writers.  It scans streams in file order. This
# also works with modern cross-reference/object streams because stream objects
# themselves may not be packed inside an object stream.
_PDF_OBJECT = re.compile(rb"(?:^|[\r\n])\s*(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj\b", re.S)
_PDF_STREAM = re.compile(rb"(<<.*?>>)\s*stream(?:\r\n|\n|\r)(.*?)\r?\n?endstream\b", re.S)


def _pdf(data: bytes, filename: str) -> str:
    """Extract text-showing operations from a bounded, unencrypted PDF."""
    if not data.lstrip().startswith(b"%PDF-"):
        raise DocumentError(f"{filename!r} is not a valid PDF file.")
    # An encrypted PDF can still contain syntactically valid-looking streams,
    # but their strings are ciphertext. Returning that as text is misleading.
    if re.search(rb"/Encrypt\b", data):
        raise DocumentError("Encrypted PDF documents are not supported.")

    decoded_streams: list[bytes] = []
    saw_stream = False
    for obj in _PDF_OBJECT.finditer(data):
        stream = _PDF_STREAM.search(obj.group(3))
        if stream is None:
            continue
        saw_stream = True
        try:
            payload = _pdf_decode_stream(stream.group(1), stream.group(2))
        except (ValueError, zlib.error):
            # Images and embedded fonts commonly use filters which do not
            # describe page instructions. One such resource must not hide the
            # readable content streams in the rest of the document.
            continue
        if len(payload) <= _MAX_MEMBER_BYTES:
            decoded_streams.append(payload)

    # Embedded ToUnicode CMaps translate a font's arbitrary character codes
    # into actual Unicode. They are often stored after page streams, so gather
    # them in a first pass. We need not understand the page's object graph:
    # choosing the map which recognizes the most bytes is reliable for normal
    # PDFs and degrades cleanly for unusual multi-font strings.
    cmaps = [mapping for payload in decoded_streams if (mapping := _pdf_cmap(payload))]
    sections = [
        text for payload in decoded_streams
        if (text := _pdf_content_text(payload, cmaps))
    ]
    if not sections:
        reason = "contains no extractable text" if saw_stream else "contains no readable streams"
        raise DocumentError(f"PDF {reason}. It may be scanned, malformed, or use unsupported filters.")
    return _clean("\n\n".join(sections))


def _pdf_decode_stream(dictionary: bytes, payload: bytes) -> bytes:
    """Apply PDF filters in declaration order, with a decompression bound."""
    match = re.search(rb"/Filter\s*(\[[^]]*\]|/[A-Za-z0-9]+)", dictionary, re.S)
    filters = re.findall(rb"/([A-Za-z0-9]+)", match.group(1)) if match else []
    result = payload
    for name in filters:
        if name in {b"FlateDecode", b"Fl"}:
            decompressor = zlib.decompressobj()
            result = decompressor.decompress(result, _MAX_MEMBER_BYTES + 1)
            if len(result) > _MAX_MEMBER_BYTES or decompressor.unconsumed_tail:
                raise ValueError("PDF stream expands beyond the safety limit")
            result += decompressor.flush(_MAX_MEMBER_BYTES + 1 - len(result))
        elif name in {b"ASCIIHexDecode", b"AHx"}:
            compact = re.sub(rb"\s+", b"", result).rstrip(b">")
            if len(compact) % 2:
                compact += b"0"
            result = bytes.fromhex(compact.decode("ascii"))
        elif name in {b"ASCII85Decode", b"A85"}:
            result = base64.a85decode(result.strip().removeprefix(b"<~").removesuffix(b"~>"), adobe=False)
        else:
            raise ValueError(f"unsupported PDF stream filter {name!r}")
        if len(result) > _MAX_MEMBER_BYTES:
            raise ValueError("PDF stream expands beyond the safety limit")
    return result


def _pdf_cmap(data: bytes) -> dict[bytes, str]:
    """Parse the bfchar/bfrange subset used by embedded ToUnicode CMaps."""
    if b"begincmap" not in data and b"beginbf" not in data:
        return {}
    mapping: dict[bytes, str] = {}

    def hex_bytes(value: bytes) -> bytes:
        return bytes.fromhex(re.sub(rb"\s+", b"", value).decode("ascii"))

    def unicode_value(value: bytes) -> str:
        raw = hex_bytes(value)
        return raw.decode("utf-16-be", errors="replace") if len(raw) % 2 == 0 else raw.decode("cp1252", errors="replace")

    for block in re.findall(rb"beginbfchar(.*?)endbfchar", data, re.S):
        for source, destination in re.findall(rb"<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]+)>", block):
            try:
                mapping[hex_bytes(source)] = unicode_value(destination)
            except (ValueError, UnicodeError):
                continue
    for block in re.findall(rb"beginbfrange(.*?)endbfrange", data, re.S):
        # Sequential destination: <0001> <0003> <0041> means A, B, C.
        for start, end, destination in re.findall(
            rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
        ):
            try:
                first, last = int(start, 16), int(end, 16)
                target = int(destination, 16)
                width, target_width = len(start) // 2, len(destination) // 2
                if last - first > 4096:
                    continue
                for offset, code in enumerate(range(first, last + 1)):
                    source = code.to_bytes(width, "big")
                    raw = (target + offset).to_bytes(target_width, "big")
                    mapping[source] = raw.decode("utf-16-be", errors="replace")
            except (ValueError, OverflowError):
                continue
        # Explicit destination array: <01> <03> [<A> <B> <C>].
        for start, end, destinations in re.findall(
            rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[([^]]*)\]", block, re.S
        ):
            try:
                first, last = int(start, 16), int(end, 16)
                width = len(start) // 2
                values = re.findall(rb"<([0-9A-Fa-f\s]+)>", destinations)
                for offset, value in enumerate(values[:max(0, last - first + 1)]):
                    mapping[(first + offset).to_bytes(width, "big")] = unicode_value(value)
            except (ValueError, OverflowError, UnicodeError):
                continue
    return mapping


def _pdf_content_text(data: bytes, cmaps: list[dict[bytes, str]]) -> str:
    """Interpret only the layout-neutral text operators in a content stream."""
    output: list[str] = []
    operands: list[object] = []
    arrays: list[list[object]] = []
    in_text = False
    for token in _pdf_tokens(data):
        if token == b"[":
            arrays.append([])
            continue
        if token == b"]":
            value: object = arrays.pop() if arrays else []
            (arrays[-1] if arrays else operands).append(value)
            continue
        if isinstance(token, (bytes, float)):
            (arrays[-1] if arrays else operands).append(token)
            continue
        # Everything else is an operator. Operands belong only to the operator
        # immediately following them, as defined by the PDF content grammar.
        if token == "BT":
            in_text = True
        elif token == "ET":
            if output and output[-1] != "\n":
                output.append("\n")
            in_text = False
        elif in_text and token in {"Tj", "'", '"'}:
            strings = [value for value in operands if isinstance(value, bytes)]
            if token in {"'", '"'} and output and output[-1] != "\n":
                output.append("\n")
            if strings:
                output.append(_pdf_string_text(strings[-1], cmaps))
        elif in_text and token == "TJ":
            sequence = next((value for value in reversed(operands) if isinstance(value, list)), [])
            for value in sequence:
                if isinstance(value, bytes):
                    output.append(_pdf_string_text(value, cmaps))
                elif isinstance(value, float) and value <= -120:
                    output.append(" ")
        elif in_text and token in {"T*", "Td", "TD", "Tm"}:
            if output and output[-1] != "\n":
                output.append("\n")
        operands.clear()
    return _clean("".join(output))


def _pdf_tokens(data: bytes):
    """Yield strings, numbers, array markers and operators from PDF syntax."""
    index = 0
    length = len(data)
    whitespace = b" \t\r\n\f\x00"
    delimiters = whitespace + b"()<>[]{}/%"
    while index < length:
        byte = data[index]
        if byte in whitespace:
            index += 1
            continue
        if byte == ord("%"):
            newline = data.find(b"\n", index)
            index = length if newline < 0 else newline + 1
            continue
        if byte == ord("("):
            value, index = _pdf_literal(data, index + 1)
            yield value
            continue
        if byte == ord("<") and index + 1 < length and data[index + 1] != ord("<"):
            end = data.find(b">", index + 1)
            if end < 0:
                return
            compact = re.sub(rb"\s+", b"", data[index + 1:end])
            if len(compact) % 2:
                compact += b"0"
            try:
                yield bytes.fromhex(compact.decode("ascii"))
            except (ValueError, UnicodeError):
                pass
            index = end + 1
            continue
        if byte in b"[]":
            yield bytes((byte,))
            index += 1
            continue
        # Names and dictionaries are operands irrelevant to text extraction.
        if byte == ord("/"):
            index += 1
            while index < length and data[index] not in delimiters:
                index += 1
            continue
        if data[index:index + 2] in {b"<<", b">>"}:
            index += 2
            continue
        end = index
        while end < length and data[end] not in delimiters:
            end += 1
        if end == index:
            index += 1
            continue
        word = data[index:end]
        index = end
        try:
            yield float(word)
        except ValueError:
            yield word.decode("latin-1")


def _pdf_literal(data: bytes, index: int) -> tuple[bytes, int]:
    """Decode a balanced PDF literal string and its backslash escapes."""
    output = bytearray()
    depth = 1
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while index < len(data) and depth:
        byte = data[index]
        index += 1
        if byte == ord("\\") and index < len(data):
            escaped = data[index]
            index += 1
            if escaped in escapes:
                output.append(escapes[escaped])
            elif escaped in b"\r\n":
                if escaped == 13 and index < len(data) and data[index] == 10:
                    index += 1
            elif 48 <= escaped <= 55:
                digits = bytes((escaped,))
                for _ in range(2):
                    if index < len(data) and 48 <= data[index] <= 55:
                        digits += bytes((data[index],))
                        index += 1
                    else:
                        break
                output.append(int(digits, 8) & 255)
            else:
                output.append(escaped)
        elif byte == ord("("):
            depth += 1
            output.append(byte)
        elif byte == ord(")"):
            depth -= 1
            if depth:
                output.append(byte)
        else:
            output.append(byte)
    return bytes(output), index


def _pdf_string_text(value: bytes, cmaps: list[dict[bytes, str]]) -> str:
    """Decode a PDF string, preferring the best matching embedded CMap."""
    if value.startswith(b"\xfe\xff"):
        return value[2:].decode("utf-16-be", errors="replace")
    if value.startswith(b"\xff\xfe"):
        return value[2:].decode("utf-16-le", errors="replace")

    best_text = ""
    best_score = 0
    for cmap in cmaps:
        pieces: list[str] = []
        index = 0
        score = 0
        widths = sorted({len(key) for key in cmap}, reverse=True)
        while index < len(value):
            match = next((value[index:index + width] for width in widths
                          if value[index:index + width] in cmap), None)
            if match is None:
                pieces.append(bytes((value[index],)).decode("cp1252", errors="replace"))
                index += 1
            else:
                pieces.append(cmap[match])
                index += len(match)
                score += len(match)
        if score > best_score:
            best_text, best_score = "".join(pieces), score
    if best_score:
        return best_text
    # PDFDocEncoding differs from Windows-1252 only for a small set of symbols;
    # cp1252 preserves ordinary Latin text far better than UTF-8 replacement.
    return value.decode("cp1252", errors="replace").replace("\x00", "")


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
