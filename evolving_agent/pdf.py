"""Small, bounded PDF text extractor using only the Python standard library.

This is intentionally not a renderer.  It handles the text-bearing subset emitted by
most office applications and report generators: indirect page content streams,
Flate/ASCII encoded streams, PDF string escapes, text-showing operators, and embedded
ToUnicode CMaps.  Scanned/image-only PDFs still require OCR, which is deliberately not
pretended here.
"""

from __future__ import annotations

import base64
import re
import zlib
from collections.abc import Iterable, Iterator

_MAX_OBJECTS = 100_000
_MAX_STREAM_BYTES = 16_000_000
_MAX_TEXT_CHARACTERS = 8_000_000
_OBJECT = re.compile(rb"(?m)^\s*(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj\b", re.DOTALL)
_REFERENCE = re.compile(rb"(\d+)\s+\d+\s+R\b")


class PdfError(Exception):
    """The PDF is malformed, encrypted, unsupported, or exceeds safety bounds."""


def extract_pdf(
    data: bytes, filename: str = "document.pdf", *, include_page_markers: bool = False
) -> str:
    """Return text in page order from a bounded, non-encrypted PDF.

    ``include_page_markers`` supports search while the default preserves plain text.
    """
    if not data.lstrip().startswith(b"%PDF-"):
        raise PdfError(f"{filename!r} is not a PDF file.")
    if re.search(rb"/Encrypt\b", data):
        raise PdfError("Encrypted PDFs are not supported.")

    objects: dict[int, bytes] = {}
    for match in _OBJECT.finditer(data):
        if len(objects) >= _MAX_OBJECTS:
            raise PdfError("PDF contains too many indirect objects.")
        objects[int(match.group(1))] = match.group(3)
    _expand_object_streams(objects)
    if not objects:
        raise PdfError("PDF contains no readable indirect objects.")

    decoded_streams: dict[int, bytes] = {}
    for number, body in objects.items():
        stream = _stream(body)
        if stream is not None:
            decoded_streams[number] = stream

    cmaps: dict[int, dict[bytes, str]] = {
        number: parsed
        for number, stream in decoded_streams.items()
        if (parsed := _cmap(stream))
    }
    font_maps: dict[int, dict[bytes, str]] = {}
    for number, body in objects.items():
        found = re.search(rb"/ToUnicode\s+(\d+)\s+\d+\s+R\b", body)
        if found and int(found.group(1)) in cmaps:
            font_maps[number] = cmaps[int(found.group(1))]

    # Resource names are local to a page/resource dictionary, but generated PDFs
    # overwhelmingly keep them stable.  Page-local aliases overwrite only while that
    # page is extracted; the global map remains a useful fallback for unusual layouts.
    global_aliases = _font_aliases(objects.values(), font_maps)
    global_xobjects = _xobject_aliases(objects.values(), objects, decoded_streams)
    fallback_map: dict[bytes, str] = {}
    for mapping in cmaps.values():
        fallback_map.update(mapping)

    pages: list[str] = []
    used_streams: set[int] = set()
    for body in _ordered_page_bodies(objects):
        aliases = dict(global_aliases)
        aliases.update(_font_aliases((body,), font_maps))
        xobjects = dict(global_xobjects)
        xobjects.update(_xobject_aliases((body,), objects, decoded_streams))
        content = re.search(rb"/Contents\s*(\[[^]]*\]|\d+\s+\d+\s+R)", body, re.DOTALL)
        if not content:
            continue
        chunks: list[str] = []
        for reference in _REFERENCE.finditer(content.group(1)):
            number = int(reference.group(1))
            stream = decoded_streams.get(number)
            if stream is not None:
                used_streams.add(number)
                text = _content_text(stream, aliases, fallback_map, xobjects)
                if text:
                    chunks.append(text)
        if chunks:
            pages.append("\n".join(chunks))

    # Tolerate PDFs whose page/content linkage uses an unsupported indirection by
    # examining remaining streams, but only streams that contain a text object.
    if not pages:
        for number, stream in decoded_streams.items():
            if number in used_streams or not re.search(rb"(?:^|\s)BT(?:\s|$)", stream):
                continue
            text = _content_text(stream, global_aliases, fallback_map, global_xobjects)
            if text:
                pages.append(text)

    if not pages:
        raise PdfError(
            "No extractable text was found. The PDF may be scanned/image-only or use an unsupported encoding."
        )
    if include_page_markers:
        # Search callers can report page identity and switch to the layout view.
        result = _clean("\n\n".join(
            f"[PDF page {number}]\n{text}" for number, text in enumerate(pages, start=1)
        ))
    else:
        result = _clean("\n\n".join(pages))
    if len(result) > _MAX_TEXT_CHARACTERS:
        raise PdfError("Extracted PDF text exceeds the safety limit.")
    return result


def extract_pdf_layout(data: bytes, page_number: int = 1, filename: str = "document.pdf") -> str:
    """Return coordinate-aware text for one page of a PDF.

    Ordinary extraction follows content-stream order, which can scramble tables,
    multi-column pages, and absolutely positioned forms.  This view interprets the
    common text positioning operators, sorts text in visual top-to-bottom order, and
    uses tabs between separately positioned runs.  It is intentionally approximate:
    it is not a renderer, but it makes generated reports substantially easier to read.
    """
    if not data.lstrip().startswith(b"%PDF-"):
        raise PdfError(f"{filename!r} is not a PDF file.")
    if re.search(rb"/Encrypt\b", data):
        raise PdfError("Encrypted PDFs are not supported.")
    if page_number < 1:
        raise PdfError("page_number must be at least 1.")

    objects: dict[int, bytes] = {}
    for match in _OBJECT.finditer(data):
        if len(objects) >= _MAX_OBJECTS:
            raise PdfError("PDF contains too many indirect objects.")
        objects[int(match.group(1))] = match.group(3)
    _expand_object_streams(objects)
    if not objects:
        raise PdfError("PDF contains no readable indirect objects.")
    streams = {
        number: decoded
        for number, body in objects.items()
        if (decoded := _stream(body)) is not None
    }
    cmaps = {
        number: parsed for number, stream in streams.items()
        if (parsed := _cmap(stream))
    }
    font_maps: dict[int, dict[bytes, str]] = {}
    for number, body in objects.items():
        found = re.search(rb"/ToUnicode\s+(\d+)\s+\d+\s+R\b", body)
        if found and int(found.group(1)) in cmaps:
            font_maps[number] = cmaps[int(found.group(1))]
    fallback: dict[bytes, str] = {}
    for mapping in cmaps.values():
        fallback.update(mapping)

    pages = _ordered_page_bodies(objects)
    if page_number > len(pages):
        raise PdfError(f"page_number {page_number} is beyond this PDF ({len(pages)} pages).")
    page = pages[page_number - 1]
    aliases = _font_aliases(objects.values(), font_maps)
    aliases.update(_font_aliases((page,), font_maps))
    content = re.search(rb"/Contents\s*(\[[^]]*\]|\d+\s+\d+\s+R)", page, re.DOTALL)
    runs: list[tuple[float, float, float, str, int]] = []
    if content:
        for reference in _REFERENCE.finditer(content.group(1)):
            stream = streams.get(int(reference.group(1)))
            if stream is not None:
                runs.extend(_positioned_text_runs(stream, aliases, fallback, len(runs)))
    if not runs:
        raise PdfError(f"No positioned text was found on PDF page {page_number}.")
    return _format_positioned_runs(runs, page_number, len(pages))


def _positioned_text_runs(
    stream: bytes,
    aliases: dict[str, dict[bytes, str]],
    fallback: dict[bytes, str],
    order_offset: int = 0,
) -> list[tuple[float, float, float, str, int]]:
    """Interpret the common PDF positioning subset into (x, y, size, text, order)."""
    operands: list[object] = []
    runs: list[tuple[float, float, float, str, int]] = []
    font_map = fallback
    font_size = 12.0
    leading = 14.4
    line_x = line_y = x = y = 0.0
    positioned = False
    # Current transformation matrix and a bounded graphics-state stack.
    ctm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    states: list[tuple[float, float, float, float, float, float]] = []

    def numbers(count: int) -> list[float] | None:
        tail = operands[-count:]
        return [float(value) for value in tail] if len(tail) == count and all(isinstance(value, float) for value in tail) else None

    def newline() -> None:
        nonlocal x, y
        x, y = line_x, line_y - leading

    def show(text: str) -> None:
        nonlocal x
        cleaned = _clean(text)
        if not cleaned:
            return
        a, b, c, d, e, f = ctm
        px, py = a * x + c * y + e, b * x + d * y + f
        size = max(1.0, font_size * max(abs(a), abs(b), abs(c), abs(d), 0.01))
        # Streams without explicit positioning still retain deterministic order.
        if not positioned:
            px, py = 0.0, -(order_offset + len(runs)) * size * 1.2
        runs.append((px, py, size, cleaned, order_offset + len(runs)))
        x += max(1, len(cleaned)) * font_size * 0.5

    for token in _tokens(stream):
        if isinstance(token, (bytes, float, list)) or (isinstance(token, str) and token.startswith("/")):
            operands.append(token)
            continue
        operator = token
        if operator == "Tf" and len(operands) >= 2 and isinstance(operands[-2], str):
            font_map = aliases.get(operands[-2][1:], fallback)
            if isinstance(operands[-1], float):
                font_size = abs(operands[-1]) or font_size
        elif operator == "TL" and (values := numbers(1)):
            leading = abs(values[0]) or leading
        elif operator == "Tm" and (values := numbers(6)):
            line_x, line_y = values[4], values[5]
            x, y, positioned = line_x, line_y, True
        elif operator in {"Td", "TD"} and (values := numbers(2)):
            line_x += values[0]; line_y += values[1]
            x, y, positioned = line_x, line_y, True
            if operator == "TD" and values[1]:
                leading = abs(values[1])
        elif operator == "T*":
            line_y -= leading; x, y = line_x, line_y
        elif operator == "cm" and (values := numbers(6)):
            a, b, c, d, e, f = ctm
            ma, mb, mc, md, me, mf = values
            ctm = (a*ma+c*mb, b*ma+d*mb, a*mc+c*md, b*mc+d*md, a*me+c*mf+e, b*me+d*mf+f)
        elif operator == "q" and len(states) < 64:
            states.append(ctm)
        elif operator == "Q" and states:
            ctm = states.pop()
        elif operator in {"Tj", "'", '"'} and operands and isinstance(operands[-1], bytes):
            if operator in {"'", '"'}:
                line_y -= leading; x, y = line_x, line_y
            show(_decode_string(operands[-1], font_map or fallback))
        elif operator == "TJ" and operands and isinstance(operands[-1], list):
            parts: list[str] = []
            for item in operands[-1]:
                if isinstance(item, bytes):
                    parts.append(_decode_string(item, font_map or fallback))
                elif isinstance(item, float) and item < -120:
                    parts.append(" ")
            show("".join(parts))
        operands.clear()
        if len(runs) > 200_000:
            raise PdfError("PDF page contains too many positioned text runs.")
    return runs


def _format_positioned_runs(
    runs: list[tuple[float, float, float, str, int]], page: int, total: int
) -> str:
    """Group nearby baselines and separate independently positioned cells by tabs."""
    ordered = sorted(runs, key=lambda run: (-run[1], run[0], run[4]))
    rows: list[list[tuple[float, float, float, str, int]]] = []
    for run in ordered:
        if not rows or abs(rows[-1][0][1] - run[1]) > max(2.0, min(rows[-1][0][2], run[2]) * 0.4):
            rows.append([run])
        else:
            rows[-1].append(run)
    rendered: list[str] = []
    for row in rows:
        row.sort(key=lambda run: (run[0], run[4]))
        cells: list[str] = []
        previous_end: float | None = None
        for x, _y, size, text, _order in row:
            estimated_end = x + max(1, len(text)) * size * 0.5
            if cells and previous_end is not None and x <= previous_end + size * 0.8:
                cells[-1] += (" " if x > previous_end + size * 0.15 else "") + text
            else:
                cells.append(text)
            previous_end = max(previous_end or estimated_end, estimated_end)
        rendered.append("\t".join(cells))
    body = "\n".join(rendered)
    if len(body) > _MAX_TEXT_CHARACTERS:
        raise PdfError("Extracted PDF layout exceeds the safety limit.")
    return f"PDF page {page}/{total} — approximate visual text layout (tabs separate positioned runs)\n{body}"


def _expand_object_streams(objects: dict[int, bytes]) -> None:
    """Expand PDF 1.5 object streams used by many modern PDF generators."""
    # Nested object streams are invalid. Iterating a snapshot also keeps hostile
    # inputs bounded and prevents mutation during iteration.
    for body in list(objects.values()):
        if not re.search(rb"/Type\s*/ObjStm\b", body):
            continue
        count_match = re.search(rb"/N\s+(\d+)\b", body)
        first_match = re.search(rb"/First\s+(\d+)\b", body)
        if not count_match or not first_match:
            continue
        count = min(int(count_match.group(1)), _MAX_OBJECTS)
        first = int(first_match.group(1))
        decoded = _stream(body)
        if decoded is None or first < 0 or first > len(decoded):
            continue
        values = [int(value) for value in re.findall(rb"\d+", decoded[:first])]
        if len(values) < count * 2:
            continue
        entries = [(values[index * 2], values[index * 2 + 1]) for index in range(count)]
        for index, (number, offset) in enumerate(entries):
            if len(objects) >= _MAX_OBJECTS:
                return
            end = entries[index + 1][1] if index + 1 < len(entries) else len(decoded) - first
            start_at, end_at = first + offset, first + end
            if 0 <= start_at <= end_at <= len(decoded):
                objects.setdefault(number, decoded[start_at:end_at].strip())


def _stream(body: bytes) -> bytes | None:
    marker = re.search(rb"\bstream(?:\r\n|\n|\r)", body)
    if not marker:
        return None
    end = body.rfind(b"endstream")
    if end < marker.end():
        raise PdfError("PDF has an unterminated stream.")
    header = body[:marker.start()]
    # Images are never text content and can be very large. Avoid inflating them;
    # this also prevents an ordinary high-resolution scan from exhausting the
    # stream budget before we can return the useful text on another page.
    if re.search(rb"/Subtype\s*/Image\b", header):
        return None
    payload = body[marker.end():end]
    # A line ending immediately before endstream is syntax, not stream data.
    payload = payload[:-2] if payload.endswith(b"\r\n") else payload[:-1] if payload.endswith((b"\n", b"\r")) else payload
    filters_match = re.search(rb"/Filter\s*(\[[^]]*\]|/[^\s<>\[\]()]+)", header, re.DOTALL)
    filters = re.findall(rb"/([A-Za-z0-9]+)", filters_match.group(1)) if filters_match else []
    try:
        for name in filters:
            if name in {b"FlateDecode", b"Fl"}:
                payload = _bounded_flate(payload)
            elif name in {b"ASCIIHexDecode", b"AHx"}:
                compact = re.sub(rb"\s+", b"", payload).rstrip(b">")
                if len(compact) % 2:
                    compact += b"0"
                payload = bytes.fromhex(compact.decode("ascii"))
            elif name in {b"ASCII85Decode", b"A85"}:
                payload = base64.a85decode(payload.strip(), adobe=payload.strip().startswith(b"<~"))
            else:
                return None
            if len(payload) > _MAX_STREAM_BYTES:
                raise PdfError("A decoded PDF stream exceeds the safety limit.")
    except (ValueError, UnicodeError, zlib.error) as malformed:
        raise PdfError(f"Could not decode a PDF stream: {malformed}") from malformed
    if len(payload) > _MAX_STREAM_BYTES:
        raise PdfError("A PDF stream exceeds the safety limit.")
    return payload


def _bounded_flate(payload: bytes) -> bytes:
    """Inflate without ever materializing more than the configured limit."""
    decoder = zlib.decompressobj()
    decoded = decoder.decompress(payload, _MAX_STREAM_BYTES + 1)
    if len(decoded) > _MAX_STREAM_BYTES or decoder.unconsumed_tail:
        raise PdfError("A decoded PDF stream exceeds the safety limit.")
    if not decoder.eof:
        # Match zlib.decompress's useful rejection of truncated streams.
        raise zlib.error("incomplete or truncated stream")
    remaining = _MAX_STREAM_BYTES + 1 - len(decoded)
    decoded += decoder.flush(remaining)
    if len(decoded) > _MAX_STREAM_BYTES:
        raise PdfError("A decoded PDF stream exceeds the safety limit.")
    return decoded


def _cmap(stream: bytes) -> dict[bytes, str]:
    """Parse the common bfchar/bfrange portions of an embedded ToUnicode CMap."""
    mapping: dict[bytes, str] = {}
    for block in re.findall(rb"beginbfchar(.*?)endbfchar", stream, re.DOTALL):
        for source, target in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            key, value = _hex_bytes(source), _unicode_hex(target)
            if key and value is not None:
                mapping[key] = value
    for block in re.findall(rb"beginbfrange(.*?)endbfrange", stream, re.DOTALL):
        pattern = rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(<([0-9A-Fa-f]+)>|\[(.*?)\])"
        for start, end, _destination, scalar, array in re.findall(pattern, block, re.DOTALL):
            first, last = int(start, 16), int(end, 16)
            if last < first or last - first > 65_536:
                continue
            width = (len(start) + 1) // 2
            if scalar:
                base = int(scalar, 16)
                destination_width = max(2, (len(scalar) + 1) // 2)
                for offset, code in enumerate(range(first, last + 1)):
                    raw = (base + offset).to_bytes(destination_width, "big")
                    value = _unicode_bytes(raw)
                    if value is not None:
                        mapping[code.to_bytes(width, "big")] = value
            else:
                targets = re.findall(rb"<([0-9A-Fa-f]+)>", array)
                for code, target in zip(range(first, last + 1), targets):
                    value = _unicode_hex(target)
                    if value is not None:
                        mapping[code.to_bytes(width, "big")] = value
    return mapping


def _ordered_page_bodies(objects: dict[int, bytes]) -> list[bytes]:
    """Follow the page tree's Kids arrays; fall back to file order if malformed."""
    roots: list[int] = []
    for body in objects.values():
        if re.search(rb"/Type\s*/Catalog\b", body):
            match = re.search(rb"/Pages\s+(\d+)\s+\d+\s+R\b", body)
            if match:
                roots.append(int(match.group(1)))
    ordered: list[bytes] = []
    visited: set[int] = set()

    def visit(number: int) -> None:
        if number in visited or len(visited) >= _MAX_OBJECTS:
            return
        visited.add(number)
        body = objects.get(number)
        if body is None:
            return
        if re.search(rb"/Type\s*/Page\b", body):
            ordered.append(body)
            return
        kids = re.search(rb"/Kids\s*\[([^]]*)\]", body, re.DOTALL)
        if kids:
            for reference in _REFERENCE.finditer(kids.group(1)):
                visit(int(reference.group(1)))

    for root in roots:
        visit(root)
    return ordered or [
        body for body in objects.values() if re.search(rb"/Type\s*/Page\b", body)
    ]


def _font_aliases(bodies: Iterable[bytes], font_maps: dict[int, dict[bytes, str]]) -> dict[str, dict[bytes, str]]:
    aliases: dict[str, dict[bytes, str]] = {}
    for body in bodies:
        for name, reference in re.findall(rb"/([^\s/<>\[\]()]+)\s+(\d+)\s+\d+\s+R\b", body):
            mapping = font_maps.get(int(reference))
            if mapping:
                aliases[name.decode("latin-1")] = mapping
    return aliases


def _xobject_aliases(
    bodies: Iterable[bytes], objects: dict[int, bytes], streams: dict[int, bytes]
) -> dict[str, tuple[int, bytes]]:
    """Map resource names to text-bearing Form XObject streams."""
    aliases: dict[str, tuple[int, bytes]] = {}
    for body in bodies:
        for name, reference in re.findall(rb"/([^\s/<>\[\]()]+)\s+(\d+)\s+\d+\s+R\b", body):
            number = int(reference)
            target = objects.get(number, b"")
            stream = streams.get(number)
            if stream is not None and re.search(rb"/Subtype\s*/Form\b", target):
                aliases[name.decode("latin-1")] = (number, stream)
    return aliases


def _content_text(
    stream: bytes,
    aliases: dict[str, dict[bytes, str]],
    fallback: dict[bytes, str],
    xobjects: dict[str, tuple[int, bytes]] | None = None,
    active_forms: frozenset[int] = frozenset(),
) -> str:
    operands: list[object] = []
    output: list[str] = []
    font_map = fallback
    for token in _tokens(stream):
        if isinstance(token, (bytes, float)) or (isinstance(token, str) and token.startswith("/")) or isinstance(token, list):
            operands.append(token)
            continue
        operator = token
        if operator == "Tf" and len(operands) >= 2 and isinstance(operands[-2], str):
            font_map = aliases.get(operands[-2][1:], fallback)
        elif operator in {"Tj", "'", '"'} and operands and isinstance(operands[-1], bytes):
            if operator in {"'", '"'}:
                output.append("\n")
            output.append(_decode_string(operands[-1], font_map or fallback))
        elif operator == "TJ" and operands and isinstance(operands[-1], list):
            for item in operands[-1]:
                if isinstance(item, bytes):
                    output.append(_decode_string(item, font_map or fallback))
                elif isinstance(item, float) and item < -120:
                    output.append(" ")
        elif operator == "Do" and operands and isinstance(operands[-1], str) and xobjects:
            target = xobjects.get(operands[-1][1:])
            if target is not None and target[0] not in active_forms and len(active_forms) < 32:
                nested = _content_text(
                    target[1], aliases, fallback, xobjects, active_forms | {target[0]}
                )
                if nested:
                    output.extend(("\n", nested, "\n"))
        elif operator in {"T*", "ET"}:
            output.append("\n")
        elif operator in {"Td", "TD"} and len(operands) >= 2:
            y = operands[-1]
            if isinstance(y, float) and abs(y) > 0.01:
                output.append("\n")
        operands.clear()
        if sum(map(len, output)) > _MAX_TEXT_CHARACTERS:
            raise PdfError("Extracted PDF text exceeds the safety limit.")
    return _clean("".join(output))


def _tokens(data: bytes) -> Iterator[object]:
    """Lex a PDF content stream, yielding arrays as nested Python lists."""
    output: list[object] = []
    stack: list[list[object]] = []
    index = 0
    whitespace = b"\x00\t\n\x0c\r "
    delimiters = whitespace + b"()<>[]{}/%"

    def emit(value: object) -> None:
        (stack[-1] if stack else output).append(value)

    while index < len(data):
        byte = data[index]
        if byte in whitespace:
            index += 1
            continue
        if byte == 37:  # comment
            newline = data.find(b"\n", index)
            index = len(data) if newline < 0 else newline + 1
            continue
        if byte == 40:
            value, index = _literal(data, index + 1)
            emit(value)
            continue
        if byte == 60 and index + 1 < len(data) and data[index + 1] != 60:
            end = data.find(b">", index + 1)
            if end < 0:
                break
            compact = re.sub(rb"\s+", b"", data[index + 1:end])
            if len(compact) % 2:
                compact += b"0"
            try:
                value = bytes.fromhex(compact.decode("ascii"))
            except (ValueError, UnicodeError):
                value = b""
            emit(value)
            index = end + 1
            continue
        if byte == 91:
            stack.append([])
            index += 1
            continue
        if byte == 93:
            if stack:
                value = stack.pop()
                emit(value)
            index += 1
            continue
        if byte == 47:
            end = index + 1
            while end < len(data) and data[end] not in delimiters:
                end += 1
            emit("/" + data[index + 1:end].decode("latin-1"))
            index = end
            continue
        # Dictionaries and stray delimiters carry no text operands.
        if byte in b"<>{}()":
            index += 1
            continue
        end = index
        while end < len(data) and data[end] not in delimiters:
            end += 1
        word = data[index:end].decode("latin-1")
        try:
            value: object = float(word)
        except ValueError:
            value = word
        emit(value)
        index = max(end, index + 1)
    yield from output


def _literal(data: bytes, index: int) -> tuple[bytes, int]:
    result = bytearray(); depth = 1
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while index < len(data) and depth:
        byte = data[index]; index += 1
        if byte == 92:
            if index >= len(data): break
            escaped = data[index]; index += 1
            if escaped in b"\r\n":
                if escaped == 13 and index < len(data) and data[index] == 10: index += 1
            elif 48 <= escaped <= 55:
                digits = bytes((escaped,))
                while len(digits) < 3 and index < len(data) and 48 <= data[index] <= 55:
                    digits += bytes((data[index],)); index += 1
                result.append(int(digits, 8) & 255)
            else: result.append(escapes.get(escaped, escaped))
        elif byte == 40:
            depth += 1; result.append(byte)
        elif byte == 41:
            depth -= 1
            if depth: result.append(byte)
        else: result.append(byte)
    return bytes(result), index


def _decode_string(raw: bytes, mapping: dict[bytes, str]) -> str:
    if mapping:
        widths = sorted({len(key) for key in mapping}, reverse=True)
        result: list[str] = []; index = 0; matched = 0
        while index < len(raw):
            for width in widths:
                value = mapping.get(raw[index:index + width])
                if value is not None:
                    result.append(value); index += width; matched += width; break
            else:
                result.append("�"); index += 1
        if matched >= max(1, len(raw) // 2):
            return "".join(result)
    if raw.startswith((b"\xfe\xff", b"\xff\xfe")):
        return raw.decode("utf-16", errors="replace")
    if len(raw) >= 2 and len(raw) % 2 == 0 and raw[::2].count(0) > len(raw) // 4:
        return raw.decode("utf-16-be", errors="replace")
    return raw.decode("cp1252", errors="replace")


def _hex_bytes(value: bytes) -> bytes:
    if len(value) % 2: value += b"0"
    try: return bytes.fromhex(value.decode("ascii"))
    except (ValueError, UnicodeError): return b""


def _unicode_hex(value: bytes) -> str | None:
    return _unicode_bytes(_hex_bytes(value))


def _unicode_bytes(value: bytes) -> str | None:
    try:
        if len(value) % 2 == 0:
            return value.decode("utf-16-be")
        return value.decode("latin-1")
    except UnicodeError:
        return None


def _clean(text: str) -> str:
    text = "".join(character if character in "\n\t" or ord(character) >= 32 else " " for character in text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
