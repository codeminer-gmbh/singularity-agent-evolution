"""Bounded, extraction-free inspection of ZIP and TAR archives.

Archive entries are never written to disk and links are never followed.  Both
metadata and actual reads are bounded so this is safe to expose directly to a
model that needs to understand an unfamiliar artifact.
"""

from __future__ import annotations

import bz2
import gzip
import io
import json
import lzma
import tarfile
import zipfile
from dataclasses import dataclass

_MAX_MEMBERS = 10_000
_MAX_TOTAL_DECLARED = 512_000_000
_MAX_MEMBER_BYTES = 8_000_000
_MAX_EXTRACTED_MEMBER_BYTES = 32_000_000
_MAX_NAME_CHARACTERS = 2_000
_MAX_TAR_STREAM_BYTES = 64_000_000


class ArchiveError(Exception):
    """An archive could not safely be inspected."""


@dataclass(frozen=True)
class _Entry:
    name: str
    size: int
    kind: str
    compressed_size: int | None = None


def read_archive_member(
    data: bytes,
    filename: str,
    member: str,
    *,
    max_bytes: int = _MAX_EXTRACTED_MEMBER_BYTES,
) -> bytes:
    """Return one exact regular member as bytes after bounded validation.

    Unlike :func:`inspect_archive`, this deliberately accepts binary content.
    It is intended for adapters that write a selected artifact back through the
    workspace's containment and atomic-write layer. Member paths are treated
    only as opaque archive keys: they are never used as filesystem paths and
    archive links are never followed.
    """
    if not isinstance(member, str) or not member:
        raise ArchiveError("Archive member must be a non-empty string.")
    if (
        not isinstance(max_bytes, int)
        or isinstance(max_bytes, bool)
        or max_bytes <= 0
        or max_bytes > _MAX_EXTRACTED_MEMBER_BYTES
    ):
        raise ArchiveError(
            f"Archive member read limit must be between 1 and {_MAX_EXTRACTED_MEMBER_BYTES} bytes."
        )
    try:
        if zipfile.is_zipfile(io.BytesIO(data)):
            return _read_zip_member(data, member, max_bytes)
        tar_data = _bounded_tar_data(data)
        if _is_tar(tar_data):
            return _read_tar_member(tar_data, member, max_bytes)
        raise ArchiveError(
            f"{filename!r} is not a supported ZIP or TAR archive "
            "(compressed TAR variants such as .tar.gz are supported)."
        )
    except ArchiveError:
        raise
    except (OSError, EOFError, ValueError, tarfile.TarError, zipfile.BadZipFile) as malformed:
        raise ArchiveError(f"{filename!r} is a malformed archive: {malformed}") from malformed


def _read_zip_member(data: bytes, requested: str, maximum: int) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        _validate_count(infos)
        _validate_metadata([
            _Entry(
                item.filename,
                item.file_size,
                "directory" if item.is_dir() else "file",
                item.compress_size,
            )
            for item in infos
        ])
        matches = [item for item in infos if item.filename == requested]
        if len(matches) != 1:
            raise ArchiveError(_match_error(requested, len(matches)))
        info = matches[0]
        if info.is_dir():
            raise ArchiveError(f"Archive member {requested!r} is a directory, not a file.")
        if info.flag_bits & 1:
            raise ArchiveError(f"Archive member {requested!r} is encrypted and cannot be read.")
        _validate_payload_limit(requested, info.file_size, maximum)
        try:
            with archive.open(info) as source:
                payload = source.read(maximum + 1)
        except (RuntimeError, NotImplementedError) as unreadable:
            raise ArchiveError(f"Archive member {requested!r} cannot be read: {unreadable}") from unreadable
        if len(payload) > maximum:
            raise ArchiveError(
                f"Archive member {requested!r} expands beyond the {maximum}-byte extraction limit."
            )
        return payload


def _read_tar_member(data: bytes, requested: str, maximum: int) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        infos = archive.getmembers()
        _validate_count(infos)
        _validate_metadata([_Entry(item.name, item.size, _tar_kind(item)) for item in infos])
        matches = [item for item in infos if item.name == requested]
        if len(matches) != 1:
            raise ArchiveError(_match_error(requested, len(matches)))
        info = matches[0]
        if not info.isfile():
            raise ArchiveError(
                f"Archive member {requested!r} is {_tar_kind(info)}, not a regular file; links are never followed."
            )
        _validate_payload_limit(requested, info.size, maximum)
        source = archive.extractfile(info)
        if source is None:
            raise ArchiveError(f"Archive member {requested!r} could not be opened.")
        with source:
            payload = source.read(maximum + 1)
        if len(payload) > maximum:
            raise ArchiveError(
                f"Archive member {requested!r} expands beyond the {maximum}-byte extraction limit."
            )
        return payload


def _validate_payload_limit(name: str, size: int, maximum: int) -> None:
    if size > maximum:
        raise ArchiveError(
            f"Archive member {name!r} is too large to extract "
            f"({size} bytes; limit {maximum})."
        )


def inspect_archive(
    data: bytes,
    filename: str,
    *,
    member: str | None = None,
    start_character: int = 1,
    max_characters: int = 10_000,
) -> str:
    """List an archive or return a bounded page of one regular text member."""
    try:
        if zipfile.is_zipfile(io.BytesIO(data)):
            text = _inspect_zip(data, member)
        else:
            tar_data = _bounded_tar_data(data)
            if _is_tar(tar_data):
                text = _inspect_tar(tar_data, member)
            else:
                raise ArchiveError(
                    f"{filename!r} is not a supported ZIP or TAR archive "
                    "(compressed TAR variants such as .tar.gz are supported)."
                )
    except ArchiveError:
        raise
    except (OSError, EOFError, ValueError, tarfile.TarError, zipfile.BadZipFile) as malformed:
        raise ArchiveError(f"{filename!r} is a malformed archive: {malformed}") from malformed
    return _page(text, start_character, max_characters)


def _bounded_tar_data(data: bytes) -> bytes:
    """Bound decompression before tarfile gets a chance to scan the stream."""
    try:
        if data.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as source:
                result = source.read(_MAX_TAR_STREAM_BYTES + 1)
        elif data.startswith(b"BZh"):
            decompressor = bz2.BZ2Decompressor()
            result = decompressor.decompress(
                data, max_length=_MAX_TAR_STREAM_BYTES + 1
            )
            if not decompressor.eof and len(result) <= _MAX_TAR_STREAM_BYTES:
                raise ArchiveError("Truncated or oversized bzip2 TAR stream.")
        elif data.startswith(b"\xfd7zXZ\x00"):
            decompressor = lzma.LZMADecompressor()
            result = decompressor.decompress(
                data, max_length=_MAX_TAR_STREAM_BYTES + 1
            )
            if not decompressor.eof and len(result) <= _MAX_TAR_STREAM_BYTES:
                raise ArchiveError("Truncated or oversized xz TAR stream.")
        else:
            return data
    except ArchiveError:
        raise
    except (OSError, EOFError, ValueError, lzma.LZMAError) as error:
        raise ArchiveError(f"Malformed compressed TAR stream: {error}") from error
    if len(result) > _MAX_TAR_STREAM_BYTES:
        raise ArchiveError("Compressed TAR expands beyond the 64 MB inspection limit.")
    return result


def _is_tar(data: bytes) -> bool:
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:"):
            return True
    except (OSError, EOFError, tarfile.TarError):
        return False


def _inspect_zip(data: bytes, requested: str | None) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        _validate_count(infos)
        entries = [
            _Entry(
                item.filename,
                item.file_size,
                "directory" if item.is_dir() else "file",
                item.compress_size,
            )
            for item in infos
        ]
        _validate_metadata(entries)
        if requested is None:
            return _listing("ZIP", entries)
        matches = [item for item in infos if item.filename == requested]
        if len(matches) != 1:
            raise ArchiveError(_match_error(requested, len(matches)))
        info = matches[0]
        if info.is_dir():
            raise ArchiveError(f"Archive member {requested!r} is a directory, not a file.")
        if info.flag_bits & 1:
            raise ArchiveError(f"Archive member {requested!r} is encrypted and cannot be read.")
        _validate_read_size(requested, info.file_size)
        try:
            with archive.open(info) as source:
                payload = source.read(_MAX_MEMBER_BYTES + 1)
        except (RuntimeError, NotImplementedError) as unreadable:
            raise ArchiveError(f"Archive member {requested!r} cannot be read: {unreadable}") from unreadable
        if len(payload) > _MAX_MEMBER_BYTES:
            raise ArchiveError(f"Archive member {requested!r} expands beyond the 8 MB read limit.")
        return _member_text(requested, payload)


def _inspect_tar(data: bytes, requested: str | None) -> str:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        infos = archive.getmembers()
        _validate_count(infos)
        entries = [
            _Entry(item.name, item.size, _tar_kind(item))
            for item in infos
        ]
        _validate_metadata(entries)
        if requested is None:
            return _listing("TAR", entries)
        matches = [item for item in infos if item.name == requested]
        if len(matches) != 1:
            raise ArchiveError(_match_error(requested, len(matches)))
        info = matches[0]
        if not info.isfile():
            raise ArchiveError(
                f"Archive member {requested!r} is {_tar_kind(info)}, not a regular file; links are never followed."
            )
        _validate_read_size(requested, info.size)
        source = archive.extractfile(info)
        if source is None:
            raise ArchiveError(f"Archive member {requested!r} could not be opened.")
        with source:
            payload = source.read(_MAX_MEMBER_BYTES + 1)
        if len(payload) > _MAX_MEMBER_BYTES:
            raise ArchiveError(f"Archive member {requested!r} expands beyond the 8 MB read limit.")
        return _member_text(requested, payload)


def _validate_count(items: list[object]) -> None:
    if len(items) > _MAX_MEMBERS:
        raise ArchiveError(f"Archive has too many members ({len(items)} > {_MAX_MEMBERS}).")


def _validate_metadata(entries: list[_Entry]) -> None:
    total = 0
    for entry in entries:
        if len(entry.name) > _MAX_NAME_CHARACTERS:
            raise ArchiveError("Archive contains an excessively long member name.")
        if entry.size < 0:
            raise ArchiveError(f"Archive member {entry.name!r} has an invalid negative size.")
        total += entry.size
        if total > _MAX_TOTAL_DECLARED:
            raise ArchiveError("Archive declares more than 512 MB of expanded content.")


def _validate_read_size(name: str, size: int) -> None:
    if size > _MAX_MEMBER_BYTES:
        raise ArchiveError(
            f"Archive member {name!r} is too large to read ({size} bytes; limit 8000000)."
        )


def _listing(kind: str, entries: list[_Entry]) -> str:
    total = sum(entry.size for entry in entries)
    lines = [f"{kind} archive: {len(entries)} members, {total} declared expanded bytes"]
    for entry in sorted(entries, key=lambda item: item.name):
        # JSON quoting keeps tabs, newlines, and control characters from forging rows.
        name = json.dumps(entry.name, ensure_ascii=False)
        detail = f"compressed={entry.compressed_size} " if entry.compressed_size is not None else ""
        lines.append(f"{entry.kind:9} size={entry.size} {detail}name={name}")
    return "\n".join(lines)


def _member_text(name: str, payload: bytes) -> str:
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = payload.decode("utf-16")
        except UnicodeError as invalid:
            raise ArchiveError(f"Archive member {name!r} is not valid UTF-16 text: {invalid}") from invalid
    else:
        if b"\x00" in payload:
            raise ArchiveError(
                f"Archive member {name!r} appears binary (contains NUL bytes); use run_command for binary analysis."
            )
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = payload.decode("utf-8", errors="replace")
            replacements = text.count("\ufffd")
            if replacements > max(8, len(text) // 50):
                raise ArchiveError(
                    f"Archive member {name!r} does not appear to be UTF-8 text; use run_command for binary analysis."
                )
    return f"Member {json.dumps(name, ensure_ascii=False)} ({len(payload)} bytes)\n{text}"


def _tar_kind(info: tarfile.TarInfo) -> str:
    if info.isfile():
        return "file"
    if info.isdir():
        return "directory"
    if info.issym():
        return "symlink"
    if info.islnk():
        return "hardlink"
    return "special"


def _match_error(name: str, count: int) -> str:
    if count == 0:
        return f"Archive has no member named {name!r}; list it first to copy the exact name."
    return f"Archive contains {count} members named {name!r}; refusing an ambiguous read."


def _page(text: str, start: int, maximum: int) -> str:
    total = len(text)
    if start > max(total, 1):
        raise ArchiveError(
            f"start_character {start} is beyond the result ({total} characters)."
        )
    end = min(total, start - 1 + maximum)
    header = f"[characters {start}-{end} of {total}]"
    if end < total:
        header += f" [more: call again with start_character={end + 1}]"
    return f"{header}\n{text[start - 1:end]}"
