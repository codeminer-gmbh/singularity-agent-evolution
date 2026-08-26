"""Bounded visual access to raster media embedded in packaged documents.

DOCX, PPTX, XLSX, EPUB, and OpenDocument files are ZIP packages. Their text
extractors cannot communicate photographs, diagrams, or slide artwork to a
multimodal model. This module enumerates only the conventional media areas,
reads one bounded member, validates it with the same raster parser used for
workspace images, and reports which document part references it.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import unquote

from evolving_agent.images import ImageError, inspect_raster

_MAX_MEMBERS = 20_000
_MAX_MEMBER_BYTES = 10_000_000
_MAX_RELATIONSHIP_BYTES = 1_000_000
_MAX_RELATIONSHIP_TOTAL_BYTES = 16_000_000
_MAX_RELATIONSHIP_FILES = 2_000
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_PACKAGE_PREFIXES = {
    ".docx": ("word/media/",),
    ".docm": ("word/media/",),
    ".pptx": ("ppt/media/",),
    ".pptm": ("ppt/media/",),
    ".xlsx": ("xl/media/",),
    ".xlsm": ("xl/media/",),
    ".odt": ("Pictures/",),
    ".ods": ("Pictures/",),
    ".odp": ("Pictures/",),
    # EPUB producers may place images anywhere except metadata.
    ".epub": ("",),
}
_DIGITS = re.compile(r"(\d+)")
_TARGET = re.compile(rb"\bTarget\s*=\s*(['\"])(.*?)\1", re.IGNORECASE)


class PackageImageError(Exception):
    """A packaged document or requested raster member cannot be inspected."""


@dataclass(frozen=True)
class PackageImage:
    data: bytes
    mime_type: str
    width: int
    height: int
    animated: bool
    index: int
    total: int
    member: str
    referenced_by: tuple[str, ...]
    reference_scan_limited: bool
    ignored_media: int


def extract_package_image(data: bytes, path: str, index: int = 1) -> PackageImage:
    """Return one raster from a ZIP-based document in stable natural order."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise PackageImageError("image_index must be a positive integer")
    suffix = PurePosixPath(path).suffix.lower()
    prefixes = _PACKAGE_PREFIXES.get(suffix)
    if prefixes is None:
        supported = ", ".join(sorted(_PACKAGE_PREFIXES))
        raise PackageImageError(
            f"{suffix or 'This file type'} is not a supported packaged document. Supported: {supported}."
        )
    try:
        with zipfile.ZipFile(BytesIO(data)) as package:
            infos = package.infolist()
            if len(infos) > _MAX_MEMBERS:
                raise PackageImageError(
                    f"The document has {len(infos)} package members; limit is {_MAX_MEMBERS}."
                )
            names = [item.filename for item in infos]
            if len(names) != len(set(names)):
                raise PackageImageError("The document has duplicate package member names.")
            if any(item.flag_bits & 1 for item in infos):
                raise PackageImageError("Encrypted package members are not supported.")

            media = [
                item for item in infos
                if not item.is_dir()
                and _in_media_area(item.filename, prefixes, suffix)
            ]
            raster = [
                item for item in media
                if PurePosixPath(item.filename).suffix.lower() in _IMAGE_SUFFIXES
            ]
            raster.sort(key=lambda item: _natural_key(item.filename))
            if not raster:
                detail = f" ({len(media)} non-raster media member(s) were ignored)" if media else ""
                raise PackageImageError(f"The document contains no supported raster media{detail}.")
            if index > len(raster):
                raise PackageImageError(
                    f"image_index {index} is out of range; the document has {len(raster)} raster image(s)."
                )
            chosen = raster[index - 1]
            if chosen.file_size > _MAX_MEMBER_BYTES:
                raise PackageImageError(
                    f"Embedded image {chosen.filename!r} is {chosen.file_size} bytes; limit is {_MAX_MEMBER_BYTES}."
                )
            with package.open(chosen) as stream:
                image_data = stream.read(_MAX_MEMBER_BYTES + 1)
            if len(image_data) > _MAX_MEMBER_BYTES:
                raise PackageImageError("The embedded image expands beyond the byte limit.")
            info = inspect_raster(image_data)
            references, reference_scan_limited = _find_references(
                package, infos, chosen.filename
            )
            return PackageImage(
                data=image_data,
                mime_type=info.mime_type,
                width=info.width,
                height=info.height,
                animated=info.animated,
                index=index,
                total=len(raster),
                member=chosen.filename,
                referenced_by=references,
                reference_scan_limited=reference_scan_limited,
                ignored_media=len(media) - len(raster),
            )
    except PackageImageError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, RuntimeError) as bad:
        raise PackageImageError(f"The packaged document is malformed or unreadable: {bad}") from bad
    except ImageError as bad:
        raise PackageImageError(f"Embedded member {chosen.filename!r} is not a valid safe raster image: {bad}") from bad


def _in_media_area(name: str, prefixes: tuple[str, ...], suffix: str) -> bool:
    if suffix == ".epub":
        return not name.startswith("META-INF/") and PurePosixPath(name).suffix.lower() in _IMAGE_SUFFIXES
    return any(name.startswith(prefix) for prefix in prefixes)


def _natural_key(name: str) -> tuple[object, ...]:
    return tuple(int(piece) if piece.isdigit() else piece.lower() for piece in _DIGITS.split(name))


def _find_references(
    package: zipfile.ZipFile, infos: list[zipfile.ZipInfo], target_member: str
) -> tuple[tuple[str, ...], bool]:
    """Best-effort bounded mapping from OOXML relationships to source parts.

    A compressed package can contain thousands of individually small expansion
    bombs. Apply aggregate byte and file budgets, not merely a per-member cap.
    Relationship metadata is optional, so exhausting either budget only marks
    the result incomplete rather than preventing visual inspection.
    """
    references: list[str] = []
    scanned_bytes = 0
    scanned_files = 0
    limited = False
    for item in infos:
        name = item.filename
        if not name.endswith(".rels") or "/_rels/" not in name:
            continue
        if item.file_size > _MAX_RELATIONSHIP_BYTES:
            limited = True
            continue
        if (
            scanned_files >= _MAX_RELATIONSHIP_FILES
            or scanned_bytes + item.file_size > _MAX_RELATIONSHIP_TOTAL_BYTES
        ):
            limited = True
            continue
        try:
            with package.open(item) as stream:
                payload = stream.read(item.file_size + 1)
        except (OSError, RuntimeError, zipfile.BadZipFile):
            continue
        if len(payload) > item.file_size:
            limited = True
            continue
        scanned_files += 1
        scanned_bytes += len(payload)
        source = _relationship_source(name)
        source_dir = posixpath.dirname(source)
        for match in _TARGET.finditer(payload):
            try:
                target = unquote(match.group(2).decode("utf-8"))
            except UnicodeDecodeError:
                continue
            if "://" in target or target.startswith("/"):
                continue
            resolved = posixpath.normpath(posixpath.join(source_dir, target))
            if resolved == target_member and source not in references:
                references.append(source)
    return tuple(references[:20]), limited or len(references) > 20


def _relationship_source(name: str) -> str:
    directory, filename = name.rsplit("/_rels/", 1)
    return f"{directory}/{filename[:-5]}"  # strip .rels
