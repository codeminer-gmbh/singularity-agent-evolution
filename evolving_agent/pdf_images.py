"""Bounded extraction of embedded JPEG images from PDF files.

This is deliberately an image extractor rather than a PDF renderer.  Rendering
arbitrary PDF graphics safely needs a large native dependency, while most
scanned PDFs store each page scan as a DCT (JPEG) image XObject.  Exposing those
objects gives the multimodal model useful access to image-only documents using
only the already-installed Pillow decoder.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from evolving_agent.images import ImageError, ImageInfo, inspect_raster

_MAX_PDF_BYTES = 64_000_000
_MAX_OBJECTS = 100_000
_MAX_IMAGE_BYTES = 10_000_000
_OBJECT = re.compile(rb"(?m)^\s*(\d+)\s+\d+\s+obj\b(.*?)\bendobj\b", re.DOTALL)


class PdfImageError(Exception):
    """A PDF cannot provide the requested safe embedded image."""


@dataclass(frozen=True)
class PdfImage:
    """One model-compatible image extracted from a PDF."""

    data: bytes
    info: ImageInfo
    index: int
    total: int
    object_number: int


def inspect_pdf_image(data: bytes, index: int, filename: str = "document.pdf") -> PdfImage:
    """Return the 1-based ``index`` of usable embedded JPEG image XObjects.

    Images are ordered by their indirect-object order in the file, which is
    normally page order for scanners.  The caption at the tool boundary makes
    clear that this is not a rendered page. Unsupported image encodings are
    omitted instead of being handed to the model as invalid image content.
    """
    if not isinstance(data, bytes) or not data.lstrip().startswith(b"%PDF-"):
        raise PdfImageError(f"{filename!r} is not a PDF file.")
    if len(data) > _MAX_PDF_BYTES:
        raise PdfImageError(
            f"PDF exceeds the {_MAX_PDF_BYTES // 1_000_000} MB inspection limit."
        )
    if re.search(rb"/Encrypt\b", data):
        raise PdfImageError("Encrypted PDFs are not supported.")
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise PdfImageError("'index' must be a positive integer.")

    candidates: list[tuple[int, bytes, ImageInfo]] = []
    object_count = 0
    for match in _OBJECT.finditer(data):
        object_count += 1
        if object_count > _MAX_OBJECTS:
            raise PdfImageError("PDF contains too many indirect objects.")
        body = match.group(2)
        if not re.search(rb"/Subtype\s*/Image\b", body):
            continue
        extracted = _jpeg_stream(body)
        if extracted is None:
            continue
        try:
            normalized, info = _bounded_model_image(extracted)
        except ImageError:
            # PDFs can contain corrupt thumbnails alongside a valid scan.
            continue
        candidates.append((int(match.group(1)), normalized, info))

    if not candidates:
        raise PdfImageError(
            "The PDF has no usable embedded JPEG image. It may be text/vector based, "
            "encrypted, or use an unsupported image encoding such as JBIG2 or CCITT."
        )
    if index > len(candidates):
        raise PdfImageError(
            f"Image index {index} is out of range; this PDF has {len(candidates)} "
            "usable embedded JPEG image(s)."
        )
    number, image, info = candidates[index - 1]
    return PdfImage(image, info, index, len(candidates), number)


def _jpeg_stream(body: bytes) -> bytes | None:
    """Decode wrappers around a DCT stream and leave JPEG compression intact."""
    marker = re.search(rb"\bstream(?:\r\n|\n|\r)", body)
    if marker is None:
        return None
    end = body.rfind(b"endstream")
    if end < marker.end():
        return None
    header = body[: marker.start()]
    filters_match = re.search(
        rb"/Filter\s*(\[[^]]*\]|/[^\s<>\[\]()]+)", header, re.DOTALL
    )
    if filters_match is None:
        return None
    filters = re.findall(rb"/([A-Za-z0-9]+)", filters_match.group(1))
    if not filters or filters[-1] not in {b"DCTDecode", b"DCT"}:
        return None

    payload = body[marker.end() : end]
    if payload.endswith(b"\r\n"):
        payload = payload[:-2]
    elif payload.endswith((b"\r", b"\n")):
        payload = payload[:-1]
    try:
        for wrapper in filters[:-1]:
            if wrapper in {b"ASCII85Decode", b"A85"}:
                stripped = payload.strip()
                payload = base64.a85decode(stripped, adobe=stripped.startswith(b"<~"))
            elif wrapper in {b"ASCIIHexDecode", b"AHx"}:
                compact = re.sub(rb"\s+", b"", payload).rstrip(b">")
                if len(compact) % 2:
                    compact += b"0"
                payload = bytes.fromhex(compact.decode("ascii"))
            else:
                return None
            if len(payload) > _MAX_PDF_BYTES:
                return None
    except (ValueError, UnicodeError):
        return None
    return payload


def _bounded_model_image(data: bytes) -> tuple[bytes, ImageInfo]:
    """Validate JPEG and, only when needed, recompress it under MCP's limit."""
    info = inspect_raster(data)
    if info.mime_type != "image/jpeg":
        raise ImageError("PDF DCT stream did not decode as JPEG")
    if len(data) <= _MAX_IMAGE_BYTES:
        return data, info
    try:
        with Image.open(BytesIO(data)) as source:
            source.load()
            # CMYK JPEG is legal in PDFs but not uniformly accepted by vision APIs.
            converted = source.convert("RGB") if source.mode not in {"L", "RGB"} else source.copy()
            output = BytesIO()
            converted.save(output, format="JPEG", quality=85, optimize=True)
            bounded = output.getvalue()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageError(f"could not recompress oversized PDF image: {exc}") from exc
    if len(bounded) > _MAX_IMAGE_BYTES:
        raise ImageError("embedded image remains larger than 10 MB after recompression")
    return bounded, inspect_raster(bounded)
