"""Safe, dependency-free inspection of ZIP and tar archives.

Probe workspaces often contain source bundles, exported data, or diagnostic
archives.  Treating those as opaque binary files forces the model to depend on
whatever command-line unpackers happen to be installed.  This module provides a
small in-memory reader with explicit bounds and never writes archive paths to
disk, so traversal names and links cannot escape the workspace.
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import tarfile
import zipfile
from dataclasses import dataclass

_MAX_MEMBERS = 2_000
_MAX_MEMBER_BYTES = 8_000_000
_MAX_EXPANDED_BYTES = 32_000_000
# Tar headers and block padding are additional to regular member payloads.
_MAX_TAR_STREAM_BYTES = 40_000_000
_MAX_NAME_CHARACTERS = 4_096


class ArchiveError(Exception):
    """An archive is unsupported, malformed, encrypted, or exceeds a bound."""


@dataclass(frozen=True)
class ArchiveMember:
    """Metadata sufficient for a useful, deterministic archive listing."""

    name: str
    size: int
    kind: str


def inspect_archive(data: bytes, filename: str, member: str | None = None) -> str:
    """List an archive, or return one regular member decoded as bounded text.

    Archive contents remain in memory.  Exact member selection (rather than
    extraction) makes path traversal and archive symlinks inert.
    """
    kind = _archive_kind(filename)
    if kind == "zip":
        return _inspect_zip(data, member)
    if kind == "tar":
        return _inspect_tar(data, filename, member)
    raise ArchiveError(
        "Unsupported archive type. Supported: .zip, .tar, .tar.gz/.tgz, "
        ".tar.bz2/.tbz2, and .tar.xz/.txz."
    )


def _archive_kind(filename: str) -> str | None:
    lower = filename.lower()
    if lower.endswith(".zip"):
        return "zip"
    if lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
        return "tar"
    return None


def _validate_entries(entries: list[ArchiveMember]) -> None:
    if len(entries) > _MAX_MEMBERS:
        raise ArchiveError(f"Archive has too many members ({len(entries)} > {_MAX_MEMBERS}).")
    expanded = 0
    for entry in entries:
        if len(entry.name) > _MAX_NAME_CHARACTERS:
            raise ArchiveError("Archive contains an excessively long member name.")
        if entry.size < 0:
            raise ArchiveError(f"Archive member {entry.name!r} has an invalid size.")
        if entry.kind == "file":
            if entry.size > _MAX_MEMBER_BYTES:
                raise ArchiveError(f"Archive member {entry.name!r} is too large to inspect.")
            expanded += entry.size
            if expanded > _MAX_EXPANDED_BYTES:
                raise ArchiveError("Archive expands beyond the 32 MB safety limit.")


def _listing(entries: list[ArchiveMember]) -> str:
    if not entries:
        return "The archive is empty."
    lines = []
    for entry in entries:
        suffix = "/" if entry.kind == "directory" and not entry.name.endswith("/") else ""
        detail = f"{entry.size} bytes" if entry.kind == "file" else entry.kind
        lines.append(f"{entry.name}{suffix} ({detail})")
    files = sum(entry.kind == "file" for entry in entries)
    return "\n".join(lines) + f"\n[{len(entries)} members; {files} regular files]"


def _selected(entries: list[ArchiveMember], requested: str) -> ArchiveMember:
    matches = [entry for entry in entries if entry.name == requested]
    if not matches:
        raise ArchiveError(f"Archive has no member named {requested!r}; omit 'member' to list it.")
    if len(matches) > 1:
        raise ArchiveError(f"Archive contains duplicate members named {requested!r}; selection is ambiguous.")
    selected = matches[0]
    if selected.kind != "file":
        raise ArchiveError(f"Archive member {requested!r} is a {selected.kind}, not a regular file.")
    return selected


def _text(payload: bytes, name: str) -> str:
    """Decode textual payloads while refusing misleading binary character soup."""
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return payload.decode("utf-16")
        except UnicodeDecodeError as malformed:
            raise ArchiveError(f"Archive member {name!r} has malformed UTF-16 text.") from malformed
    sample = payload[:8192]
    if b"\x00" in sample:
        raise ArchiveError(f"Archive member {name!r} appears to be binary, not text.")
    controls = sum(byte < 32 and byte not in b"\t\n\r\f\b" for byte in sample)
    if sample and controls / len(sample) > 0.02:
        raise ArchiveError(f"Archive member {name!r} appears to be binary, not text.")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Legacy source/data archives commonly contain Windows-1252 text. It
        # maps every byte and is preferable to a response full of U+FFFD.
        return payload.decode("cp1252")


def _inspect_zip(data: bytes, member: str | None) -> str:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError) as malformed:
        raise ArchiveError(f"The file is not a valid ZIP archive: {malformed}") from malformed
    entries = [
        ArchiveMember(info.filename.replace("\\", "/"), info.file_size,
                      "directory" if info.is_dir() else "file")
        for info in infos
    ]
    _validate_entries(entries)
    if member is None:
        return _listing(entries)
    selected = _selected(entries, member)
    info = infos[entries.index(selected)]
    if info.flag_bits & 1:
        raise ArchiveError(f"Archive member {member!r} is encrypted and cannot be read.")
    try:
        with archive.open(info) as source:
            payload = source.read(_MAX_MEMBER_BYTES + 1)
    except (OSError, RuntimeError, zipfile.BadZipFile) as malformed:
        raise ArchiveError(f"Could not decompress {member!r}: {malformed}") from malformed
    if len(payload) > _MAX_MEMBER_BYTES or len(payload) != info.file_size:
        raise ArchiveError(f"Archive member {member!r} exceeds or contradicts its declared size.")
    return _text(payload, member)


def _bounded_tar_stream(data: bytes, filename: str) -> bytes:
    """Decompress a tar container with a hard bound before parsing metadata.

    Tar parsers may consume PAX/GNU metadata before yielding a member, so
    checking sizes only during iteration is too late for a decompression bomb.
    """
    lower = filename.lower()
    compressed = io.BytesIO(data)
    if lower.endswith((".tar.gz", ".tgz")):
        source = gzip.GzipFile(fileobj=compressed, mode="rb")
    elif lower.endswith((".tar.bz2", ".tbz2")):
        source = bz2.BZ2File(compressed, mode="rb")
    elif lower.endswith((".tar.xz", ".txz")):
        source = lzma.LZMAFile(compressed, mode="rb")
    else:
        if len(data) > _MAX_TAR_STREAM_BYTES:
            raise ArchiveError("Tar archive exceeds the 40 MB stream safety limit.")
        return data
    try:
        with source:
            expanded = source.read(_MAX_TAR_STREAM_BYTES + 1)
    except (OSError, EOFError, lzma.LZMAError) as malformed:
        raise ArchiveError(f"Could not decompress tar archive: {malformed}") from malformed
    if len(expanded) > _MAX_TAR_STREAM_BYTES:
        raise ArchiveError("Compressed tar expands beyond the 40 MB stream safety limit.")
    return expanded


def _inspect_tar(data: bytes, filename: str, member: str | None) -> str:
    stream = _bounded_tar_stream(data, filename)
    try:
        archive = tarfile.open(fileobj=io.BytesIO(stream), mode="r:")
        infos: list[tarfile.TarInfo] = []
        expanded = 0
        # Iterate rather than getmembers so member-count and declared-size
        # limits stop parsing early on hostile archives.
        for info in archive:
            infos.append(info)
            if len(infos) > _MAX_MEMBERS:
                raise ArchiveError(f"Archive has too many members (more than {_MAX_MEMBERS}).")
            partial = ArchiveMember(info.name, info.size, _tar_kind(info))
            _validate_entries([partial])
            if partial.kind == "file":
                expanded += partial.size
                if expanded > _MAX_EXPANDED_BYTES:
                    raise ArchiveError("Archive expands beyond the 32 MB safety limit.")
    except ArchiveError:
        raise
    except (tarfile.TarError, OSError, EOFError) as malformed:
        raise ArchiveError(f"The file is not a valid tar archive: {malformed}") from malformed
    entries = [ArchiveMember(info.name, info.size, _tar_kind(info)) for info in infos]
    _validate_entries(entries)
    if member is None:
        return _listing(entries)
    selected = _selected(entries, member)
    info = infos[entries.index(selected)]
    try:
        source = archive.extractfile(info)
        if source is None:
            raise ArchiveError(f"Could not open archive member {member!r}.")
        with source:
            payload = source.read(_MAX_MEMBER_BYTES + 1)
    except ArchiveError:
        raise
    except (tarfile.TarError, OSError, EOFError) as malformed:
        raise ArchiveError(f"Could not decompress {member!r}: {malformed}") from malformed
    if len(payload) > _MAX_MEMBER_BYTES or len(payload) != info.size:
        raise ArchiveError(f"Archive member {member!r} exceeds or contradicts its declared size.")
    return _text(payload, member)


def _tar_kind(info: tarfile.TarInfo) -> str:
    if info.isfile():
        return "file"
    if info.isdir():
        return "directory"
    if info.issym() or info.islnk():
        return "link"
    return "special"
