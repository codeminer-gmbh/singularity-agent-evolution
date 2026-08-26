"""Bounded extraction of visual assets embedded in documents.

Text extraction loses charts, diagrams, screenshots, and scanned pages.  Office,
OpenDocument, and EPUB files keep those visuals as ordinary ZIP members, while
many scanned PDFs keep pages as DCT (JPEG) image streams.  This module exposes
those already-compressed images without rendering documents or adding a large
native PDF dependency.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from .images import ImageError, ImageInfo, inspect_raster

_MAX_MEMBERS = 2_000
_MAX_MEMBER_BYTES = 10_000_000
_MAX_EXPANDED_BYTES = 32_000_000
_MAX_PDF_STREAMS = 1_000
_MAX_PDF_DICTIONARY_BYTES = 65_536
_MAX_LISTED_IMAGES = 100
_SUPPORTED_PACKAGES = frozenset({".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp", ".epub"})


class DocumentImageError(Exception):
    """The document cannot safely provide embedded model-supported images."""


@dataclass(frozen=True)
class DocumentImage:
    """One validated image and its document-local identity."""

    name: str
    data: bytes
    info: ImageInfo


def extract_document_images(data: bytes, filename: str) -> tuple[DocumentImage, ...]:
    """Return validated PNG/JPEG/GIF/WebP assets in stable document order.

    Unsupported image encodings are omitted.  This is intentional: PDF often
    contains masks, fonts, and raw compressed pixel planes that are not image
    files and cannot safely be sent directly to a multimodal API.
    """
    if not isinstance(data, bytes):
        raise DocumentImageError("document data must be bytes")
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix == ".pdf":
        return _pdf_jpegs(data)
    if suffix not in _SUPPORTED_PACKAGES:
        supported = ", ".join([".pdf", *sorted(_SUPPORTED_PACKAGES)])
        raise DocumentImageError(
            f"Unsupported document type {suffix or '(none)'}. Supported: {supported}."
        )
    return _package_images(data)


def describe_document_images(images: tuple[DocumentImage, ...], filename: str) -> str:
    """Produce a compact numbered listing whose indices can be requested."""
    if not images:
        return (
            f"No directly inspectable PNG, JPEG, GIF, or WebP images were found in {filename!r}. "
            "PDF vector artwork and raw/CCITT image streams require rendering and are not included."
        )
    lines = [
        f"Embedded images in {filename!r} ({len(images)} found); call again with image_number:"
    ]
    for number, image in enumerate(images[:_MAX_LISTED_IMAGES], 1):
        animation = ", animated" if image.info.animated else ""
        lines.append(
            f"{number}. {image.name} — {image.info.width}x{image.info.height}{animation}, "
            f"{image.info.mime_type}, {len(image.data)} bytes"
        )
    if len(images) > _MAX_LISTED_IMAGES:
        lines.append(
            f"… {len(images) - _MAX_LISTED_IMAGES} more not shown; image_number accepts "
            f"{_MAX_LISTED_IMAGES + 1}–{len(images)}."
        )
    return "\n".join(lines)


def _validated(name: str, payload: bytes) -> DocumentImage | None:
    if not payload or len(payload) > _MAX_MEMBER_BYTES:
        return None
    try:
        info = inspect_raster(payload)
    except ImageError:
        return None
    return DocumentImage(name, payload, info)


def _package_images(data: bytes) -> tuple[DocumentImage, ...]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        members = archive.infolist()
    except (zipfile.BadZipFile, OSError) as malformed:
        raise DocumentImageError(f"The file is not a valid document ZIP package: {malformed}") from malformed
    if len(members) > _MAX_MEMBERS:
        raise DocumentImageError(f"Document has too many archive members ({len(members)} > {_MAX_MEMBERS}).")

    expanded = 0
    images: list[DocumentImage] = []
    for member in members:
        if member.is_dir():
            continue
        if member.flag_bits & 1:
            raise DocumentImageError("Encrypted document members are not supported.")
        if member.file_size > _MAX_MEMBER_BYTES:
            # A huge member cannot be an eligible image, but it still counts
            # toward the package expansion bound below.
            expanded += member.file_size
            if expanded > _MAX_EXPANDED_BYTES:
                raise DocumentImageError("Document expands beyond the 32 MB safety limit.")
            continue
        expanded += member.file_size
        if expanded > _MAX_EXPANDED_BYTES:
            raise DocumentImageError("Document expands beyond the 32 MB safety limit.")
        try:
            with archive.open(member) as source:
                payload = source.read(member.file_size + 1)
        except (OSError, RuntimeError, zipfile.BadZipFile) as malformed:
            raise DocumentImageError(f"Could not read document member {member.filename!r}: {malformed}") from malformed
        if len(payload) != member.file_size:
            raise DocumentImageError(f"Document member {member.filename!r} has inconsistent size metadata.")
        image = _validated(member.filename, payload)
        if image is not None:
            images.append(image)
    return tuple(images)


_STREAM = re.compile(rb"(?<![A-Za-z])stream(?:\r\n|\n|\r)")
_LENGTH = re.compile(rb"/Length\s+(\d+)\b")


def _pdf_jpegs(data: bytes) -> tuple[DocumentImage, ...]:
    if not data.startswith(b"%PDF-"):
        raise DocumentImageError("The file is not a PDF (missing %PDF header).")
    images: list[DocumentImage] = []
    streams_seen = 0
    for match in _STREAM.finditer(data):
        streams_seen += 1
        if streams_seen > _MAX_PDF_STREAMS:
            raise DocumentImageError(f"PDF has too many streams (more than {_MAX_PDF_STREAMS}).")
        # Restrict filter and length discovery to this object's pre-stream
        # dictionary.  Looking arbitrarily far backward could inherit a filter
        # from an unrelated object.
        object_start = data.rfind(b" obj", max(0, match.start() - _MAX_PDF_DICTIONARY_BYTES), match.start())
        dictionary = data[object_start + 4 if object_start >= 0 else max(0, match.start() - _MAX_PDF_DICTIONARY_BYTES):match.start()]
        if not re.search(rb"/DCTDecode\b", dictionary):
            continue
        start = match.end()
        lengths = list(_LENGTH.finditer(dictionary))
        payload: bytes | None = None
        if lengths:
            length = int(lengths[-1].group(1))
            if 0 < length <= _MAX_MEMBER_BYTES and start + length <= len(data):
                payload = data[start:start + length]
        if payload is None:
            end = data.find(b"endstream", start, min(len(data), start + _MAX_MEMBER_BYTES + 16))
            if end < 0:
                continue
            payload = data[start:end].rstrip(b"\r\n")
        image = _validated(f"PDF JPEG stream {streams_seen}", payload)
        if image is not None:
            images.append(image)
    return tuple(images)
