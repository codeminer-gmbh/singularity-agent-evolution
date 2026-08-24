"""Contained filesystem operations used by the agent's MCP tools.

All paths are interpreted relative to one workspace.  Links are deliberately
excluded: allowing one to be followed would make a workspace escape possible.
"""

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
    """A requested filesystem operation is unavailable or unsafe."""


@dataclass(frozen=True)
class FileEntry:
    relative_path: str
    byte_size: int


class Workspace:
    """The single directory which file-oriented tools may access."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def prepare(self) -> None:
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise WorkspaceError(f"The workspace {self._root} cannot be used: {error}") from error
        if not self._root.is_dir():
            raise WorkspaceError(f"The workspace {self._root} is not a directory.")

    def resolve(self, relative_path: str) -> Path:
        """Resolve a nonempty, link-free relative path beneath the root."""
        wanted = relative_path.strip()
        if not wanted:
            raise WorkspaceError("A path is required.")
        parts = PurePosixPath(wanted).parts
        if wanted.startswith("/") or ".." in parts:
            raise WorkspaceError(f"{wanted!r} must be a relative path that stays inside the workspace.")
        root = self._root.resolve()
        _refuse_symlink_components(root, PurePosixPath(wanted))
        resolved = (root / wanted).resolve()
        if resolved != root and root not in resolved.parents:
            raise WorkspaceError(f"{wanted!r} resolves outside the workspace and will not be used.")
        return resolved

    def entries(self, *, limit: int | None = _MAX_LISTED_FILES) -> tuple[FileEntry, ...]:
        """List regular source files in order.

        The default cap protects a model context.  Callers establishing an
        integrity digest may pass ``None`` so the digest really covers the
        whole tree rather than merely its first five hundred files.
        """
        root = self._root.resolve()
        if not root.is_dir():
            return ()
        found: list[FileEntry] = []
        for path in _contained_paths(root):
            relative = path.relative_to(root)
            if _is_skipped(relative):
                continue
            try:
                size = path.stat().st_size
            except OSError:
                # A concurrently removed file is not an entry we can publish.
                continue
            found.append(FileEntry(relative.as_posix(), size))
            if limit is not None and len(found) >= limit:
                break
        return tuple(found)

    def is_empty(self) -> bool:
        return not self.entries(limit=1)

    def read_text(self, relative_path: str, *, max_bytes: int = _MAX_READ_BYTES) -> str:
        path = self.resolve(relative_path)
        if not path.is_file():
            raise WorkspaceError(f"{relative_path!r} is not a file in the workspace.")
        try:
            content = path.read_bytes()
        except OSError as error:
            raise WorkspaceError(f"{relative_path!r} could not be read: {error}") from error
        text = content[:max_bytes].decode("utf-8", errors="replace")
        return text if len(content) <= max_bytes else f"{text}\n... [truncated at {max_bytes} bytes]"

    def write_text(self, relative_path: str, content: str) -> int:
        path = self.resolve(relative_path)
        try:
            encoded = content.encode("utf-8")
        except UnicodeEncodeError as error:
            raise WorkspaceError(f"{relative_path!r} could not be written: {error}. Send content that is text.") from error
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return _replace_text_atomically(path, encoded)
        except OSError as error:
            raise WorkspaceError(f"{relative_path!r} could not be written: {error}") from error

    def delete(self, relative_path: str) -> None:
        path = self.resolve(relative_path)
        if path == self._root.resolve():
            raise WorkspaceError("The workspace itself cannot be deleted.")
        if not path.exists():
            raise WorkspaceError(f"{relative_path!r} does not exist in the workspace.")
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as error:
            raise WorkspaceError(f"{relative_path!r} could not be removed: {error}") from error

    def copy_tree_from(self, source: Path) -> int:
        origin = source.resolve()
        if not origin.is_dir():
            raise WorkspaceError(f"There is no source tree at {origin}.")
        self.prepare()
        copied = 0
        for path in _contained_paths(origin):
            relative = path.relative_to(origin)
            if _is_skipped(relative):
                continue
            target = self._root / relative
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            except OSError as error:
                raise WorkspaceError(f"{relative.as_posix()!r} could not be copied into the workspace: {error}") from error
            copied += 1
        return copied

    def clear(self) -> None:
        root = self._root.resolve()
        if not root.is_dir():
            return
        for path in sorted(root.iterdir()):
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError as error:
                raise WorkspaceError(f"The workspace could not be cleared: {error}") from error

    def digest(self) -> str:
        """Hash every admitted file, not just the context-sized listing."""
        running = hashlib.sha256()
        root = self._root.resolve()
        for entry in self.entries(limit=None):
            running.update(entry.relative_path.encode("utf-8"))
            try:
                running.update((root / entry.relative_path).read_bytes())
            except OSError as error:
                raise WorkspaceError(f"{entry.relative_path!r} could not be read for a digest: {error}") from error
        return running.hexdigest()


def _replace_text_atomically(path: Path, encoded: bytes) -> int:
    """Stage bytes beside a destination, then atomically replace it."""
    descriptor: int | None = None
    temporary = ""
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=".evolving-agent-", dir=path.parent)
        if path.exists():
            os.fchmod(descriptor, stat.S_IMODE(path.stat().st_mode))
        with os.fdopen(descriptor, "wb") as staged:
            descriptor = None
            staged.write(encoded)
            staged.flush()
            os.fsync(staged.fileno())
        os.replace(temporary, path)
        temporary = ""
        return len(encoded)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _is_skipped(relative: Path) -> bool:
    return any(part in _SKIPPED_DIRECTORY_NAMES for part in relative.parts) or relative.suffix in _BYTECODE_SUFFIXES


def _refuse_symlink_components(root: Path, relative: PurePosixPath) -> None:
    current = root
    for part in relative.parts:
        current /= part
        try:
            status = current.lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            raise WorkspaceError(f"{relative.as_posix()!r} could not be inspected: {error}") from error
        if stat.S_ISLNK(status.st_mode):
            raise WorkspaceError(f"{relative.as_posix()!r} contains a symbolic link and will not be used.")


def _contained_paths(root: Path) -> Iterator[Path]:
    """Yield regular files recursively, sorted, without following links."""
    try:
        children = sorted(root.iterdir())
    except OSError:
        return
    for child in children:
        if child.is_symlink():
            continue
        if child.is_dir():
            yield from _contained_paths(child)
        elif child.is_file():
            yield child
