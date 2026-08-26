"""Bounded extraction of raster image XObjects from PDF files.

This is deliberately not a PDF renderer.  It covers the high-value case that
text extraction cannot: scanned documents and PDFs containing charts or
photographs.  Images are returned in document object order for visual
inspection, without writing derived files into the user's workspace.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
import zlib
from dataclasses import dataclass

from PIL import Image


_MAX_PDF_BYTES = 32_000_000
_MAX_OBJECTS = 100_000
_MAX_PIXELS = 40_000_000
_MAX_DECODED_BYTES = 120_000_000
_OBJECT = re.compile(rb"(?m)(\d+)\s+(\d+)\s+obj\b")
_NAME = re.compile(rb"/([A-Za-z0-9]+)")


class PdfImageError(ValueError):
    """A PDF cannot yield the requested inspectable image."""


@dataclass(frozen=True)
class PdfImage:
    """One extracted PDF image plus navigation metadata."""

    data: bytes
    mime_type: str
    width: int
    height: int
    index: int
    total: int
    object_number: int


def _integer(dictionary: bytes, name: bytes) -> int | None:
    # An indirect value such as `/Length 12 0 R` is not the integer 12.
    match = re.search(
        rb"/" + name + rb"\s+(\d+)\b(?!\s+\d+\s+R\b)", dictionary
    )
    return int(match.group(1)) if match else None


def _filters(dictionary: bytes) -> list[bytes]:
    match = re.search(rb"/Filter\s*(/\w+|\[(?:[^\]]|\][^>])*\])", dictionary)
    if not match:
        return []
    return _NAME.findall(match.group(1))


def _stream(body: bytes, dictionary: bytes) -> bytes | None:
    marker = re.search(rb"\bstream(?:\r\n|\n|\r)", body)
    if not marker:
        return None
    start = marker.end()
    length = _integer(dictionary, b"Length")
    if length is not None and start + length <= len(body):
        return body[start : start + length]
    end = body.find(b"endstream", start)
    return None if end < 0 else body[start:end].rstrip(b"\r\n")


def _flate(data: bytes) -> bytes:
    inflater = zlib.decompressobj()
    decoded = inflater.decompress(data, _MAX_DECODED_BYTES + 1)
    if len(decoded) > _MAX_DECODED_BYTES or inflater.unconsumed_tail:
        raise PdfImageError("a PDF image expands beyond the safe decoding limit")
    decoded += inflater.flush(_MAX_DECODED_BYTES + 1 - len(decoded))
    if len(decoded) > _MAX_DECODED_BYTES:
        raise PdfImageError("a PDF image expands beyond the safe decoding limit")
    return decoded


def _decode_wrappers(data: bytes, filters: list[bytes]) -> tuple[bytes, bytes | None]:
    terminal = None
    for item in filters:
        if item in {b"DCTDecode", b"DCT"}:
            terminal = b"jpeg"
            break
        if item == b"JPXDecode":
            terminal = b"jpx"
            break
        if item in {b"FlateDecode", b"Fl"}:
            data = _flate(data)
        elif item in {b"ASCII85Decode", b"A85"}:
            try:
                value = data.strip()
                # PDF uses the Adobe terminator but permits omission of <~.
                if value.endswith(b"~>") and not value.startswith(b"<~"):
                    value = b"<~" + value
                data = base64.a85decode(value, adobe=value.startswith(b"<~"))
            except (ValueError, binascii.Error) as error:
                raise PdfImageError(f"invalid ASCII85 PDF image data: {error}") from error
        elif item in {b"ASCIIHexDecode", b"AHx"}:
            value = re.sub(rb"\s+", b"", data).rstrip(b">")
            if len(value) % 2:
                value += b"0"
            try:
                data = bytes.fromhex(value.decode("ascii"))
            except ValueError as error:
                raise PdfImageError("invalid ASCIIHex PDF image data") from error
        else:
            raise PdfImageError(f"unsupported PDF image filter /{item.decode('latin1')}")
    return data, terminal


def _undo_predictor(data: bytes, dictionary: bytes, width: int, channels: int) -> bytes:
    predictor = _integer(dictionary, b"Predictor") or 1
    row_bytes = width * channels
    if predictor == 1:
        return data
    if predictor == 2:  # TIFF horizontal differencing, 8-bit components.
        output = bytearray(data)
        for row in range(0, len(output), row_bytes):
            for column in range(channels, min(row_bytes, len(output) - row)):
                output[row + column] = (output[row + column] + output[row + column - channels]) & 255
        return bytes(output)
    if not 10 <= predictor <= 15:
        raise PdfImageError(f"unsupported PDF image predictor {predictor}")
    stride = row_bytes + 1
    if len(data) % stride:
        raise PdfImageError("truncated PNG-predicted PDF image data")
    output = bytearray()
    previous = bytearray(row_bytes)
    for start in range(0, len(data), stride):
        kind = data[start]
        row = bytearray(data[start + 1 : start + stride])
        for x in range(row_bytes):
            left = row[x - channels] if x >= channels else 0
            above = previous[x]
            upper_left = previous[x - channels] if x >= channels else 0
            if kind == 1:
                row[x] = (row[x] + left) & 255
            elif kind == 2:
                row[x] = (row[x] + above) & 255
            elif kind == 3:
                row[x] = (row[x] + ((left + above) // 2)) & 255
            elif kind == 4:
                estimate = left + above - upper_left
                distances = (abs(estimate - left), abs(estimate - above), abs(estimate - upper_left))
                row[x] = (row[x] + (left, above, upper_left)[distances.index(min(distances))]) & 255
            elif kind != 0:
                raise PdfImageError(f"invalid PNG predictor filter {kind}")
        output.extend(row)
        previous = row
    return bytes(output)


def _convert(raw: bytes, dictionary: bytes, filters: list[bytes]) -> tuple[bytes, str, int, int]:
    width = _integer(dictionary, b"Width")
    height = _integer(dictionary, b"Height")
    bits = _integer(dictionary, b"BitsPerComponent") or 8
    if not width or not height or width * height > _MAX_PIXELS:
        raise PdfImageError("a PDF image has missing or unsafe dimensions")
    raw, terminal = _decode_wrappers(raw, filters)
    if terminal is not None:
        try:
            with Image.open(io.BytesIO(raw)) as opened:
                actual_width, actual_height = opened.size
                if terminal == b"jpx":
                    # MCP/model image transports do not consistently accept
                    # JPEG 2000, so normalize it to universally supported PNG.
                    opened.load()
                    output = io.BytesIO()
                    opened.save(output, format="PNG")
                    return output.getvalue(), "image/png", actual_width, actual_height
                opened.verify()
        except Exception as error:
            raise PdfImageError(f"invalid encoded PDF image: {error}") from error
        return raw, "image/jpeg", actual_width, actual_height
    if bits != 8:
        raise PdfImageError(f"unsupported {bits}-bit unencoded PDF image")
    if re.search(rb"/ColorSpace\s*/DeviceGray\b", dictionary):
        mode, channels = "L", 1
    elif re.search(rb"/ColorSpace\s*/DeviceCMYK\b", dictionary):
        mode, channels = "CMYK", 4
    else:
        mode, channels = "RGB", 3
    raw = _undo_predictor(raw, dictionary, width, channels)
    expected = width * height * channels
    if len(raw) < expected:
        raise PdfImageError("truncated unencoded PDF image data")
    try:
        image = Image.frombytes(mode, (width, height), raw[:expected])
        output = io.BytesIO()
        image.save(output, format="PNG")
    except Exception as error:
        raise PdfImageError(f"could not render PDF image pixels: {error}") from error
    return output.getvalue(), "image/png", width, height


def _unsupported_reason(dictionary: bytes, filters: list[bytes]) -> str | None:
    """Cheaply reject formats we cannot show, without expanding every stream."""
    known = {
        b"DCTDecode", b"DCT", b"JPXDecode", b"FlateDecode", b"Fl",
        b"ASCII85Decode", b"A85", b"ASCIIHexDecode", b"AHx",
    }
    unknown = next((item for item in filters if item not in known), None)
    if unknown:
        return f"unsupported PDF image filter /{unknown.decode('latin1')}"
    encoded = any(item in {b"DCTDecode", b"DCT", b"JPXDecode"} for item in filters)
    bits = _integer(dictionary, b"BitsPerComponent") or 8
    if not encoded and bits != 8:
        return f"unsupported {bits}-bit unencoded PDF image"
    if not encoded and not re.search(
        rb"/ColorSpace\s*/Device(?:Gray|RGB|CMYK)\b", dictionary
    ):
        return "unsupported or missing unencoded PDF image color space"
    width = _integer(dictionary, b"Width")
    height = _integer(dictionary, b"Height")
    if not width or not height or width * height > _MAX_PIXELS:
        return "a PDF image has missing or unsafe dimensions"
    return None


def extract_pdf_image(pdf: bytes, image_index: int = 1) -> PdfImage:
    """Return one supported image XObject, indexed in PDF object order."""
    if len(pdf) > _MAX_PDF_BYTES:
        raise PdfImageError("PDF exceeds the 32 MB inspection limit")
    if not pdf.startswith(b"%PDF-"):
        raise PdfImageError("file is not a PDF")
    if image_index < 1:
        raise PdfImageError("image_index must be at least 1")
    starts = list(_OBJECT.finditer(pdf))
    if len(starts) > _MAX_OBJECTS:
        raise PdfImageError("PDF has too many objects to inspect safely")
    images: list[tuple[bytes, bytes, list[bytes], int]] = []
    failures: list[str] = []
    for position, match in enumerate(starts):
        end = starts[position + 1].start() if position + 1 < len(starts) else len(pdf)
        body = pdf[match.end() : end]
        dictionary_end = body.find(b">>")
        if dictionary_end < 0:
            continue
        dictionary = body[: dictionary_end + 2]
        if not re.search(rb"/Subtype\s*/Image\b", dictionary):
            continue
        data = _stream(body, dictionary)
        if data is None:
            failures.append(f"object {match.group(1).decode()} has no readable stream")
            continue
        filters = _filters(dictionary)
        reason = _unsupported_reason(dictionary, filters)
        if reason:
            failures.append(f"object {match.group(1).decode()}: {reason}")
            continue
        images.append((data, dictionary, filters, int(match.group(1))))
    if image_index > len(images):
        detail = f"; skipped {len(failures)} unsupported image(s): {failures[0]}" if failures else ""
        raise PdfImageError(
            f"PDF has {len(images)} inspectable embedded image(s), so image_index {image_index} is unavailable{detail}"
        )
    raw, dictionary, filters, object_number = images[image_index - 1]
    data, mime, width, height = _convert(raw, dictionary, filters)
    return PdfImage(data, mime, width, height, image_index, len(images), object_number)
