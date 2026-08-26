"""Safe visual access to raster images embedded in packaged documents.

DOCX, PPTX, XLSX, EPUB, and OpenDocument files are ZIP packages.  Their text
extractors cannot communicate photographs, slide diagrams, or charts to a
multimodal model.  This module locates package media without extracting it to
the workspace, validates each raster, and returns one image with stable
navigation metadata.
"""

from __future__ import annotations

import io
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import PurePosixPath

from evolving_agent.images import ImageError, ImageInfo, inspect_raster

_MAX_PACKAGE_BYTES = 64_000_000
_MAX_MEMBERS = 10_000
_MAX_IMAGES = 1_000
_MAX_IMAGE_BYTES = 10_000_000
_MAX_TOTAL_MEDIA_BYTES = 128_000_000
_RASTER_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})


class DocumentImageError(ValueError):
    """A packaged document cannot yield the requested raster image."""


@dataclass(frozen=True)
class DocumentImage:
    """One validated package image and its navigation metadata."""

    data: bytes
    info: ImageInfo
    member: str
    index: int
    total: int


def _media_prefixes(path: str, names: set[str]) -> tuple[str, ...]:
    """Validate the outer document kind and return its semantic media roots."""
    suffix = PurePosixPath(path).suffix.lower()
    if "[Content_Types].xml" in names:
        if suffix in {".docx", ".docm", ".dotx", ".dotm"} and any(
            name.startswith("word/") for name in names
        ):
            return ("word/media/",)
        if suffix in {".pptx", ".pptm", ".potx", ".potm", ".ppsx", ".ppsm"} and any(
            name.startswith("ppt/") for name in names
        ):
            return ("ppt/media/",)
        if suffix in {".xlsx", ".xlsm", ".xltx", ".xltm"} and any(
            name.startswith("xl/") for name in names
        ):
            return ("xl/media/",)
    if suffix == ".epub" and "META-INF/container.xml" in names:
        # EPUB images may live under any publication-specific content root.
        return ("",)
    if suffix in {".odt", ".ods", ".odp"} and "META-INF/manifest.xml" in names:
        return ("Pictures/",)
    raise DocumentImageError(
        "file is not a recognized DOCX, PPTX, XLSX, EPUB, or OpenDocument package"
    )


def extract_document_image(package: bytes, path: str, image_index: int = 1) -> DocumentImage:
    """Return one validated embedded raster in package member order."""
    if not isinstance(package, bytes):
        raise DocumentImageError("document data must be bytes")
    if len(package) > _MAX_PACKAGE_BYTES:
        raise DocumentImageError("document exceeds the 64 MB image-inspection limit")
    if not isinstance(image_index, int) or isinstance(image_index, bool) or image_index < 1:
        raise DocumentImageError("image_index must be an integer of at least 1")

    try:
        archive = zipfile.ZipFile(io.BytesIO(package))
    except (zipfile.BadZipFile, OSError) as error:
        raise DocumentImageError(f"document is not a readable ZIP package: {error}") from error

    with archive:
        members = archive.infolist()
        if len(members) > _MAX_MEMBERS:
            raise DocumentImageError("document has too many package members to inspect safely")
        names = {item.filename for item in members}
        prefixes = _media_prefixes(path, names)
        candidates: list[zipfile.ZipInfo] = []
        total_size = 0
        for item in members:
            name = item.filename
            # Backslashes and traversal are never legitimate OPC/EPUB member names.
            parts = PurePosixPath(name).parts
            if item.is_dir() or "\\" in name or ".." in parts or name.startswith("/"):
                continue
            if not any(name.startswith(prefix) for prefix in prefixes):
                continue
            if PurePosixPath(name).suffix.lower() not in _RASTER_SUFFIXES:
                continue
            if item.flag_bits & 1:
                raise DocumentImageError(f"embedded image {name!r} is encrypted")
            if item.file_size > _MAX_IMAGE_BYTES:
                raise DocumentImageError(
                    f"embedded image {name!r} exceeds the 10 MB inspection limit"
                )
            total_size += item.file_size
            if total_size > _MAX_TOTAL_MEDIA_BYTES:
                raise DocumentImageError("document media exceeds the safe expansion limit")
            candidates.append(item)
            if len(candidates) > _MAX_IMAGES:
                raise DocumentImageError("document contains too many images to inspect safely")

        valid: list[tuple[zipfile.ZipInfo, bytes, ImageInfo]] = []
        skipped: list[str] = []
        for item in candidates:
            try:
                data = archive.read(item)
                if len(data) != item.file_size:
                    raise DocumentImageError(f"embedded image {item.filename!r} is truncated")
                info = inspect_raster(data)
            except (
                zipfile.BadZipFile,
                zlib.error,
                EOFError,
                OSError,
                RuntimeError,
                NotImplementedError,
                ImageError,
            ) as error:
                skipped.append(f"{item.filename}: {error}")
                continue
            valid.append((item, data, info))

    if image_index > len(valid):
        detail = f"; skipped {len(skipped)} invalid image(s): {skipped[0]}" if skipped else ""
        raise DocumentImageError(
            f"document has {len(valid)} inspectable embedded image(s), so image_index "
            f"{image_index} is unavailable{detail}"
        )
    item, data, info = valid[image_index - 1]
    return DocumentImage(data, info, item.filename, image_index, len(valid))
