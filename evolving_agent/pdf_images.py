"""Safely expose image-based PDF pages to multimodal models.

This is deliberately an image-XObject extractor rather than a PDF renderer: it needs
no system binary, handles the common scanner output formats, and fails explicitly
when a page requires vector rendering or an unsupported image codec.
"""

from __future__ import annotations

import io
import re
import struct
import zlib
from dataclasses import dataclass

from PIL import Image

from .images import ImageError, inspect_raster
from .pdf import _OBJECT, _REFERENCE, _ordered_page_bodies

_MAX_OBJECTS = 100_000
_MAX_PIXELS = 40_000_000
_MAX_DECODED = 160_000_000


class PdfImageError(Exception):
    """A PDF page cannot safely be represented by an embedded raster image."""


@dataclass(frozen=True)
class PdfPageImage:
    """The dominant embedded raster for one PDF page."""

    data: bytes
    width: int
    height: int
    source_filter: str
    image_count: int


def extract_pdf_page_image(data: bytes, page_number: int, filename: str = "document.pdf") -> PdfPageImage:
    """Extract the dominant raster image used by a 1-based PDF page.

    Scanner-produced PDFs normally paint one full-page image. If a page paints
    multiple images, selecting the largest is a useful, deterministic overview.
    """
    if not data.lstrip().startswith(b"%PDF-"):
        raise PdfImageError(f"{filename!r} is not a PDF file.")
    if re.search(rb"/Encrypt\b", data):
        raise PdfImageError("Encrypted PDFs are not supported.")
    objects: dict[int, bytes] = {}
    for match in _OBJECT.finditer(data):
        if len(objects) >= _MAX_OBJECTS:
            raise PdfImageError("PDF contains too many indirect objects.")
        objects[int(match.group(1))] = match.group(3)
    pages = _ordered_page_bodies(objects)
    if not pages:
        raise PdfImageError("PDF contains no discoverable pages.")
    if page_number < 1 or page_number > len(pages):
        raise PdfImageError(f"page_number {page_number} is outside this {len(pages)}-page PDF.")
    page = pages[page_number - 1]

    # Follow the page's resource/content/parent references, bounded against hostile
    # reference graphs. This captures both direct and inherited resource dictionaries.
    related = [page]
    pending = [int(match.group(1)) for match in _REFERENCE.finditer(page)]
    visited: set[int] = set()
    while pending and len(visited) < 2_000:
        number = pending.pop()
        if number in visited:
            continue
        visited.add(number)
        body = objects.get(number)
        if body is None:
            continue
        related.append(body)
        # Do not descend through image bytes interpreted as references.
        header = body.split(b"stream", 1)[0]
        pending.extend(int(match.group(1)) for match in _REFERENCE.finditer(header))

    aliases: dict[bytes, int] = {}
    for body in related:
        header = body.split(b"stream", 1)[0]
        for name, number in re.findall(rb"/([^\s/<>\[\]()]+)\s+(\d+)\s+\d+\s+R\b", header):
            target = objects.get(int(number), b"")
            if re.search(rb"/Subtype\s*/Image\b", target.split(b"stream", 1)[0]):
                aliases[name] = int(number)

    # Search only /Contents streams. Resource dictionaries mention every image
    # alias and must not make an unpainted thumbnail look like page content.
    used: set[bytes] = set()
    content_bodies: list[bytes] = []
    contents = re.search(rb"/Contents\s+(\[[^]]*\]|\d+\s+\d+\s+R)", page, re.DOTALL)
    if contents:
        for reference in _REFERENCE.finditer(contents.group(1)):
            body = objects.get(int(reference.group(1)))
            if body is not None:
                content_bodies.append(body)
    elif _raw_stream(page) is not None:
        content_bodies.append(page)
    for body in content_bodies:
        stream = _raw_stream(body)
        if stream is None:
            continue
        header = body.split(b"stream", 1)[0]
        if re.search(rb"/Filter\s*/(?:FlateDecode|Fl)\b", header):
            try:
                stream = zlib.decompress(stream)
            except zlib.error:
                continue
        used.update(re.findall(rb"/([^\s/<>\[\]()]+)\s+Do\b", stream))
    candidate_numbers = {
        number for name, number in aliases.items()
        if (not content_bodies and not used) or name in used
    }
    if not candidate_numbers:
        raise PdfImageError(
            f"Page {page_number} has no supported embedded raster image; it may be vector/text-only."
        )

    candidates: list[PdfPageImage] = []
    failures: list[str] = []
    for number in candidate_numbers:
        try:
            candidates.append(_decode_image(objects[number]))
        except PdfImageError as error:
            failures.append(str(error))
    if not candidates:
        detail = failures[0] if failures else "no decodable image"
        raise PdfImageError(f"Page {page_number}'s raster images are unsupported: {detail}")
    chosen = max(candidates, key=lambda item: item.width * item.height)
    return PdfPageImage(chosen.data, chosen.width, chosen.height, chosen.source_filter, len(candidates))


def _raw_stream(body: bytes) -> bytes | None:
    marker = re.search(rb"\bstream(?:\r\n|\n|\r)", body)
    if not marker:
        return None
    end = body.rfind(b"endstream")
    if end < marker.end():
        return None
    payload = body[marker.end():end]
    return payload[:-2] if payload.endswith(b"\r\n") else payload[:-1] if payload.endswith((b"\n", b"\r")) else payload


def _integer(header: bytes, name: bytes) -> int:
    match = re.search(rb"/" + name + rb"\s+(\d+)\b", header)
    if not match:
        raise PdfImageError(f"image is missing /{name.decode('ascii')}")
    return int(match.group(1))


def _decode_image(body: bytes) -> PdfPageImage:
    marker = re.search(rb"\bstream(?:\r\n|\n|\r)", body)
    payload = _raw_stream(body)
    if marker is None or payload is None:
        raise PdfImageError("image has no complete stream")
    header = body[:marker.start()]
    width, height = _integer(header, b"Width"), _integer(header, b"Height")
    if width <= 0 or height <= 0 or width * height > _MAX_PIXELS:
        raise PdfImageError("image dimensions are invalid or exceed the 40-megapixel safety limit")
    filters_match = re.search(rb"/Filter\s*(\[[^]]*\]|/[^\s<>\[\]()]+)", header, re.DOTALL)
    filters = re.findall(rb"/([A-Za-z0-9]+)", filters_match.group(1)) if filters_match else []
    if filters and filters[-1] in {b"DCTDecode", b"DCT"}:
        try:
            info = inspect_raster(payload)
        except ImageError as error:
            raise PdfImageError(f"invalid JPEG image stream: {error}") from error
        if info.width != width or info.height != height:
            raise PdfImageError("JPEG dimensions disagree with the PDF image dictionary")
        return PdfPageImage(payload, width, height, "JPEG", 1)
    if filters in ([b"CCITTFaxDecode"], [b"CCF"]):
        return _decode_ccitt(payload, header, width, height)
    if any(item not in {b"FlateDecode", b"Fl"} for item in filters) or len(filters) > 1:
        names = ", ".join(item.decode("ascii", "replace") for item in filters) or "uncompressed"
        raise PdfImageError(f"image filter {names} is not supported (JPEG and 8-bit Flate are supported)")
    if filters:
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(payload, _MAX_DECODED + 1)
            if len(raw) > _MAX_DECODED or decoder.unconsumed_tail or not decoder.eof:
                raise PdfImageError("Flate image is truncated or exceeds the decoded-size limit")
            raw += decoder.flush(_MAX_DECODED + 1 - len(raw))
        except zlib.error as error:
            raise PdfImageError(f"invalid Flate image: {error}") from error
    else:
        raw = payload
    bits = _integer(header, b"BitsPerComponent")
    if bits != 8:
        raise PdfImageError(f"{bits}-bit image samples are unsupported")
    color = re.search(rb"/ColorSpace\s*/(DeviceGray|DeviceRGB|DeviceCMYK)\b", header)
    if not color:
        raise PdfImageError("only DeviceGray, DeviceRGB, and DeviceCMYK are supported")
    mode = {b"DeviceGray": "L", b"DeviceRGB": "RGB", b"DeviceCMYK": "CMYK"}[color.group(1)]
    components = len(mode)
    columns_match = re.search(rb"/Columns\s+(\d+)\b", header)
    columns = int(columns_match.group(1)) if columns_match else width
    predictor_match = re.search(rb"/Predictor\s+(\d+)\b", header)
    predictor = int(predictor_match.group(1)) if predictor_match else 1
    raw = _undo_predictor(raw, predictor, columns, height, components)
    expected = width * height * components
    if columns != width or len(raw) != expected:
        raise PdfImageError(f"decoded image has {len(raw)} bytes; expected {expected}")
    try:
        image = Image.frombytes(mode, (width, height), raw)
        if mode == "CMYK":
            image = image.convert("RGB")
        output = io.BytesIO()
        image.save(output, format="PNG", optimize=True)
    except (OSError, ValueError) as error:
        raise PdfImageError(f"could not construct image: {error}") from error
    return PdfPageImage(output.getvalue(), width, height, "Flate", 1)


def _decode_ccitt(payload: bytes, header: bytes, width: int, height: int) -> PdfPageImage:
    """Wrap a PDF Group-4 fax strip in a minimal TIFF container for Pillow.

    CCITT Group 4 is one of the dominant encodings in monochrome scanned PDFs.
    The encoded strip is already TIFF-compatible; constructing the small header
    avoids a renderer dependency and leaves libtiff/Pillow to validate the bitstream.
    Group 3 has materially different option flags and is rejected explicitly.
    """
    k_match = re.search(rb"/K\s+(-?\d+)\b", header)
    k = int(k_match.group(1)) if k_match else 0
    if k >= 0:
        raise PdfImageError("only Group 4 (/K -1) CCITT fax images are supported")
    if not payload:
        raise PdfImageError("CCITT image stream is empty")
    # TIFF PhotometricInterpretation: 0 = WhiteIsZero, 1 = BlackIsZero.
    # PDF's default /BlackIs1 false means zero bits represent black.
    black_is_one = bool(re.search(rb"/BlackIs1\s+true\b", header))
    photometric = 0 if black_is_one else 1
    tags = (
        (256, 4, 1, width),        # ImageWidth
        (257, 4, 1, height),       # ImageLength
        (258, 3, 1, 1),            # BitsPerSample
        (259, 3, 1, 4),            # Compression = CCITT Group 4
        (262, 3, 1, photometric),  # PhotometricInterpretation
        (273, 4, 1, 110),          # StripOffsets
        (278, 4, 1, height),       # RowsPerStrip
        (279, 4, 1, len(payload)), # StripByteCounts
    )
    directory = bytearray(b"II*\x00\x08\x00\x00\x00" + struct.pack("<H", len(tags)))
    for tag, kind, count, value in tags:
        directory.extend(struct.pack("<HHII", tag, kind, count, value))
    directory.extend(b"\x00\x00\x00\x00")
    try:
        with Image.open(io.BytesIO(bytes(directory) + payload)) as image:
            image.load()
            if image.size != (width, height):
                raise PdfImageError("CCITT dimensions disagree with the PDF image dictionary")
            output = io.BytesIO()
            image.convert("L").save(output, format="PNG", optimize=True)
    except (OSError, ValueError) as error:
        raise PdfImageError(f"invalid Group 4 CCITT image stream: {error}") from error
    return PdfPageImage(output.getvalue(), width, height, "CCITT Group 4", 1)


def _undo_predictor(raw: bytes, predictor: int, columns: int, rows: int, components: int) -> bytes:
    row_size = columns * components
    if predictor in {0, 1}:
        return raw
    if predictor == 2:
        if len(raw) != row_size * rows:
            return raw
        output = bytearray(raw)
        for row in range(rows):
            start = row * row_size
            for index in range(components, row_size):
                output[start + index] = (output[start + index] + output[start + index - components]) & 255
        return bytes(output)
    if not 10 <= predictor <= 15 or len(raw) != (row_size + 1) * rows:
        raise PdfImageError(f"unsupported or malformed predictor {predictor}")
    output = bytearray()
    previous = bytearray(row_size)
    offset = 0
    for _ in range(rows):
        kind = raw[offset]
        current = bytearray(raw[offset + 1:offset + 1 + row_size])
        offset += row_size + 1
        for index in range(row_size):
            left = current[index - components] if index >= components else 0
            up = previous[index]
            upper_left = previous[index - components] if index >= components else 0
            if kind == 1:
                current[index] = (current[index] + left) & 255
            elif kind == 2:
                current[index] = (current[index] + up) & 255
            elif kind == 3:
                current[index] = (current[index] + ((left + up) // 2)) & 255
            elif kind == 4:
                estimate = left + up - upper_left
                nearest = min((left, up, upper_left), key=lambda value: abs(estimate - value))
                current[index] = (current[index] + nearest) & 255
            elif kind != 0:
                raise PdfImageError(f"invalid PNG predictor row filter {kind}")
        output.extend(current)
        previous = current
    return bytes(output)
