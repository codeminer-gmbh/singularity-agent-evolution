"""Safe, bounded filesystem access for the agent's designated workspace."""

import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_MAX_READ_BYTES = 64_000
_MAX_LISTED_FILES = 500
_SKIPPED_DIRECTORY_NAMES = frozenset({"__pycache__", ".git"})
_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})


class WorkspaceError(Exception):
    """A workspace operation was unsafe or could not be completed."""


@dataclass(frozen=True)
class FileEntry:
    relative_path: str
    byte_size: int


def _refuse_root_symlink_components(root: Path) -> None:
    """Refuse a root whose existing lexical path contains a symbolic link."""
    lexical = Path(os.path.abspath(os.fspath(root)))
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current /= part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            return
        except OSError as error:
            raise WorkspaceError(f"The workspace {root} cannot be inspected: {error}") from error
        if stat.S_ISLNK(mode):
            raise WorkspaceError(
                f"The workspace {root} passes through symbolic link {current} and cannot be used."
            )


def _is_skipped(relative: Path) -> bool:
    return any(part in _SKIPPED_DIRECTORY_NAMES for part in relative.parts) or relative.suffix in _BYTECODE_SUFFIXES


def _contained_paths(root: Path) -> Iterator[Path]:
    """Walk regular files without following links, failing closed on errors."""
    try:
        with os.scandir(root) as directory:
            children = sorted(directory, key=lambda entry: entry.name)
    except OSError as error:
        raise WorkspaceError(f"The workspace cannot be traversed: {error}") from error
    for child in children:
        path = Path(child.path)
        try:
            mode = child.stat(follow_symlinks=False).st_mode
        except OSError as error:
            raise WorkspaceError(f"{path.name!r} could not be inspected: {error}") from error
        if stat.S_ISLNK(mode):
            continue
        if stat.S_ISDIR(mode):
            yield from _contained_paths(path)
        elif stat.S_ISREG(mode):
            yield path


class Workspace:
    """The one tree this agent may read and write."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def prepare(self) -> None:
        _refuse_root_symlink_components(self._root)
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise WorkspaceError(f"The workspace {self._root} cannot be used: {error}") from error
        self._checked_root()

    def _checked_root(self) -> Path:
        """Return the root after rechecking it was not swapped for a link.

        Commands executed by the model can mutate the tree between tool calls.
        Checking at prepare time alone is therefore insufficient: a later
        ``resolve()`` could otherwise follow a newly planted root symlink.
        """
        _refuse_root_symlink_components(self._root)
        try:
            if not self._root.is_dir():
                raise WorkspaceError(f"The workspace {self._root} is not a directory.")
            return self._root.resolve(strict=True)
        except OSError as error:
            raise WorkspaceError(f"The workspace {self._root} cannot be inspected: {error}") from error

    def resolve(self, relative_path: str) -> Path:
        wanted = relative_path.strip()
        if not wanted:
            raise WorkspaceError("A path is required.")
        parts = PurePosixPath(wanted).parts
        if wanted.startswith("/") or ".." in parts:
            raise WorkspaceError(f"{wanted!r} must be a relative path that stays inside the workspace.")
        root = self._checked_root()
        current = root
        # lstat each existing component before resolve can follow it.
        for part in parts:
            current /= part
            try:
                mode = os.lstat(current).st_mode
            except FileNotFoundError:
                break
            except OSError as error:
                raise WorkspaceError(f"{wanted!r} cannot be inspected: {error}") from error
            if stat.S_ISLNK(mode):
                raise WorkspaceError(f"{wanted!r} passes through a symbolic link and will not be used.")
        resolved = (root / wanted).resolve()
        if resolved != root and root not in resolved.parents:
            raise WorkspaceError(f"{wanted!r} resolves outside the workspace and will not be used.")
        return resolved

    def iter_entries(self) -> Iterator[FileEntry]:
        root = self._checked_root()
        for path in _contained_paths(root):
            relative = path.relative_to(root)
            if _is_skipped(relative):
                continue
            try:
                size = path.stat().st_size
            except OSError as error:
                raise WorkspaceError(f"{relative.as_posix()!r} could not be inspected: {error}") from error
            yield FileEntry(relative.as_posix(), size)

    def entries(self) -> tuple[FileEntry, ...]:
        return tuple(entry for _, entry in zip(range(_MAX_LISTED_FILES), self.iter_entries()))

    def is_empty(self) -> bool:
        return not any(self.iter_entries())

    def read_text(self, relative_path: str) -> str:
        path = self.resolve(relative_path)
        try:
            if not path.is_file():
                raise WorkspaceError(f"{relative_path!r} is not a file.")
            with path.open("rb") as handle:
                data = handle.read(_MAX_READ_BYTES + 1)
        except OSError as error:
            raise WorkspaceError(f"{relative_path!r} could not be read: {error}") from error
        text = data[:_MAX_READ_BYTES].decode("utf-8", errors="replace")
        if len(data) > _MAX_READ_BYTES:
            text += f"\n... [truncated at {_MAX_READ_BYTES} bytes]"
        return text

    def write_text(self, relative_path: str, content: str) -> int:
        path = self.resolve(relative_path)
        if path == self._checked_root():
            raise WorkspaceError("The workspace root cannot be replaced.")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Recheck after mkdir: a concurrently introduced link must not be used.
            path = self.resolve(relative_path)
            encoded = content.encode("utf-8")
            # Replacement must not unexpectedly discard an existing file's
            # permissions (notably executable bits on scripts).
            try:
                previous_mode = stat.S_IMODE(os.lstat(path).st_mode)
            except FileNotFoundError:
                previous_mode = None
            descriptor, temporary = tempfile.mkstemp(prefix=".write-", dir=path.parent)
            try:
                if previous_mode is not None:
                    os.fchmod(descriptor, previous_mode)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
            return len(encoded)
        except WorkspaceError:
            raise
        except (OSError, UnicodeError) as error:
            raise WorkspaceError(f"{relative_path!r} could not be written: {error}") from error

    def delete(self, relative_path: str) -> None:
        path = self.resolve(relative_path)
        if path == self._checked_root():
            raise WorkspaceError("The workspace root cannot be deleted.")
        try:
            mode = os.lstat(path).st_mode
            if stat.S_ISDIR(mode):
                shutil.rmtree(path)
            else:
                path.unlink()
        except FileNotFoundError:
            raise WorkspaceError(f"{relative_path!r} does not exist.") from None
        except OSError as error:
            raise WorkspaceError(f"{relative_path!r} could not be deleted: {error}") from error

    def clear(self) -> None:
        root = self._checked_root()
        try:
            with os.scandir(root) as directory:
                names = [entry.name for entry in directory]
            for name in names:
                path = root / name
                mode = os.lstat(path).st_mode
                if stat.S_ISDIR(mode) and not stat.S_ISLNK(mode):
                    shutil.rmtree(path)
                else:
                    path.unlink()
        except OSError as error:
            raise WorkspaceError(f"The workspace could not be cleared: {error}") from error

    def copy_tree_from(self, source: Path) -> int:
        """Copy eligible regular files from source, preserving a source tree safely."""
        source_root = Path(source)
        try:
            if not source_root.is_dir():
                raise WorkspaceError(f"The source {source} is not a directory.")
            source_root = source_root.resolve(strict=True)
        except OSError as error:
            raise WorkspaceError(f"The source {source} cannot be inspected: {error}") from error
        self._checked_root()
        copied = 0
        for path in _contained_paths(source_root):
            relative = path.relative_to(source_root)
            if _is_skipped(relative):
                continue
            try:
                content = path.read_bytes()
                target = self.resolve(relative.as_posix())
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            except OSError as error:
                raise WorkspaceError(f"{relative.as_posix()!r} could not be copied: {error}") from error
            copied += 1
        return copied

    def digest(self) -> str:
        digest = hashlib.sha256()
        for entry in self.iter_entries():
            path_bytes = entry.relative_path.encode("utf-8")
            # Length prefixes make the tree encoding unambiguous even when a
            # file contains delimiter-like bytes.
            digest.update(len(path_bytes).to_bytes(8, "big"))
            digest.update(path_bytes)
            try:
                with self.resolve(entry.relative_path).open("rb") as handle:
                    remaining = entry.byte_size
                    digest.update(remaining.to_bytes(8, "big"))
                    while block := handle.read(131072):
                        digest.update(block)
            except OSError as error:
                raise WorkspaceError(f"{entry.relative_path!r} could not be hashed: {error}") from error
        return digest.hexdigest()
