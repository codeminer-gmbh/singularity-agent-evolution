"""The one directory this agent may read and write.

Every file operation the model asks for goes through this class, and every path
it names is resolved against one root and refused if it leaves it. That is the
whole containment story: the tools cannot be talked into touching the agent's
own image, and a model that asks for ``../../etc/passwd`` gets an error message
rather than a file.

Walking the tree obeys the same boundary. A symbolic link is never followed and
never listed, so a link a command dropped in the workspace cannot make this
class read, hash or publish a byte from outside it.  The workspace root itself
is also required to be a real directory: otherwise every carefully checked
relative path would still be rooted in a link to an arbitrary location.
"""

import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_PARENT_SEGMENT = ".."

_MAX_READ_BYTES = 64_000
"""How much of one file a read returns, so a large file cannot fill the context."""

_MAX_LISTED_FILES = 500
"""How many paths one model-facing listing returns, so a large tree cannot fill the context."""

_SKIPPED_DIRECTORY_NAMES = frozenset({"__pycache__", ".git"})
"""Directories that are never copied into a workspace and never listed.

Interpreter bytecode and version-control metadata are not source: copied into a
successor they would be published as part of it.
"""

_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})


class WorkspaceError(Exception):
    """A file operation this workspace will not perform."""


@dataclass(frozen=True)
class FileEntry:
    """One file of the workspace, as a listing reports it."""

    relative_path: str
    byte_size: int


class Workspace:
    """A contained directory tree: the only files this agent can touch."""

    def __init__(self, root: Path) -> None:
        """Hold the root every path is resolved against.

        Args:
            root: Directory the workspace lives in. It need not exist yet;
                :meth:`prepare` creates it.

        """
        self._root = root

    @property
    def root(self) -> Path:
        """Return the directory this workspace is rooted at."""
        return self._root

    def prepare(self) -> None:
        """Make sure the root exists and is a real directory.

        A directory symlink is deliberately not accepted here.  Resolving it
        before checking paths would make all later containment checks describe
        its target, while operations such as copying and clearing still start
        at the configured workspace spelling.  Refusing it keeps the boundary
        named by ``AGENT_WORKSPACE`` intact.

        Raises:
            WorkspaceError: If the root exists as something other than a real
                directory, or cannot be created.

        """
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as unusable:
            raise WorkspaceError(
                f"The workspace {self._root} cannot be used: {unusable}"
            ) from unusable
        try:
            if self._root.is_symlink():
                raise WorkspaceError(
                    f"The workspace {self._root} must not be a symbolic link."
                )
            if not self._root.is_dir():
                raise WorkspaceError(f"The workspace {self._root} is not a directory.")
        except OSError as unusable:
            raise WorkspaceError(
                f"The workspace {self._root} cannot be inspected: {unusable}"
            ) from unusable

    def resolve(self, relative_path: str) -> Path:
        """Return the absolute path one relative path names inside this tree.

        Args:
            relative_path: Path as the caller supplied it, relative to the
                root.

        Returns:
            The absolute path, guaranteed to lie inside the root.

        Raises:
            WorkspaceError: If the path is blank, absolute, or would leave the
                tree — including by way of a symbolic link.

        """
        wanted = relative_path.strip()
        if not wanted:
            raise WorkspaceError("A path is required.")
        parts = PurePosixPath(wanted).parts
        if wanted.startswith("/") or _PARENT_SEGMENT in parts:
            raise WorkspaceError(
                f"{wanted!r} must be a relative path that stays inside the workspace."
            )
        root = self._root.resolve()
        _refuse_symlink_components(root, PurePosixPath(wanted))
        resolved = (root / wanted).resolve()
        if resolved != root and root not in resolved.parents:
            raise WorkspaceError(
                f"{wanted!r} resolves outside the workspace and will not be used."
            )
        return resolved

    def iter_entries(self) -> Iterator[FileEntry]:
        """Yield every eligible regular file in stable order, without a limit.

        This is deliberately separate from :meth:`entries`: the latter is a
        model-facing preview and must be finite, while correctness operations
        such as successor validation must inspect the complete source tree.
        Links, bytecode, and metadata use the same exclusion rules in both
        views.
        """
        root = self._root.resolve()
        if not root.is_dir():
            return
        for path in _contained_paths(root):
            relative = path.relative_to(root)
            if _is_skipped(relative):
                continue
            try:
                byte_size = path.stat().st_size
            except OSError as unreadable:
                raise WorkspaceError(
                    f"{relative.as_posix()!r} could not be inspected: {unreadable}"
                ) from unreadable
            yield FileEntry(relative.as_posix(), byte_size)

    def entries(self) -> tuple[FileEntry, ...]:
        """Return a bounded, sorted preview of regular files in the tree.

        The limit protects the model context. Code that makes a correctness
        decision must use :meth:`iter_entries` instead, so a file after this
        preview cannot evade validation or change detection.
        """
        found: list[FileEntry] = []
        for entry in self.iter_entries():
            found.append(entry)
            if len(found) == _MAX_LISTED_FILES:
                break
        return tuple(found)

    def is_empty(self) -> bool:
        """Report whether the tree holds no file worth improving on."""
        return next(self.iter_entries(), None) is None

    def read_text(self, relative_path: str, *, max_bytes: int = _MAX_READ_BYTES) -> str:
        """Return one file's text, truncated to a readable size."""
        path = self.resolve(relative_path)
        if not path.is_file():
            raise WorkspaceError(f"{relative_path!r} is not a file in the workspace.")
        try:
            content = path.read_bytes()
        except OSError as unreadable:
            raise WorkspaceError(
                f"{relative_path!r} could not be read: {unreadable}"
            ) from unreadable
        text = content[:max_bytes].decode("utf-8", errors="replace")
        if len(content) > max_bytes:
            return f"{text}\n... [truncated at {max_bytes} bytes]"
        return text

    def write_text(self, relative_path: str, content: str) -> int:
        """Write one file, creating the directories it needs."""
        path = self.resolve(relative_path)
        try:
            encoded = content.encode("utf-8")
        except UnicodeEncodeError as unencodable:
            raise WorkspaceError(
                f"{relative_path!r} could not be written: {unencodable}. Send content that is text."
            ) from unencodable
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            written = _replace_text_atomically(path, encoded)
        except OSError as unwritable:
            raise WorkspaceError(
                f"{relative_path!r} could not be written: {unwritable}"
            ) from unwritable
        return written

    def delete(self, relative_path: str) -> None:
        """Remove one file or one directory tree from the workspace."""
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
        except OSError as undeletable:
            raise WorkspaceError(
                f"{relative_path!r} could not be deleted: {undeletable}"
            ) from undeletable

    def copy_tree_from(self, source: Path) -> int:
        """Copy eligible files from ``source`` into this workspace.

        The source is walked without following links.  This lets an empty
        mounted workspace be populated from the image without trusting source
        metadata or copying its virtual environment.
        """
        origin = source.resolve()
        if not origin.is_dir():
            raise WorkspaceError(f"The source {source} is not a directory.")
        copied = 0
        for path in _contained_paths(origin):
            relative = path.relative_to(origin)
            if _is_skipped(relative):
                continue
            target = self._root / relative
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            except OSError as uncopyable:
                raise WorkspaceError(
                    f"{relative.as_posix()!r} could not be copied into the workspace: {uncopyable}"
                ) from uncopyable
            copied += 1
        return copied

    def clear(self) -> None:
        """Remove everything in the tree, leaving the root in place."""
        root = self._root.resolve()
        if not root.is_dir():
            return
        for path in sorted(root.iterdir()):
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError as undeletable:
                raise WorkspaceError(
                    f"The workspace could not be cleared: {undeletable}"
                ) from undeletable

    def digest(self) -> str:
        """Return one value that changes whenever eligible content changes."""
        running = hashlib.sha256()
        root = self._root.resolve()
        for path in _contained_paths(root):
            relative = path.relative_to(root)
            if _is_skipped(relative):
                continue
            try:
                content = path.read_bytes()
            except OSError as unreadable:
                raise WorkspaceError(
                    f"{relative.as_posix()!r} could not be read for the workspace digest: {unreadable}"
                ) from unreadable
            encoded_path = relative.as_posix().encode("utf-8")
            running.update(len(encoded_path).to_bytes(8, "big"))
            running.update(encoded_path)
            running.update(len(content).to_bytes(8, "big"))
            running.update(content)
        return running.hexdigest()


def _replace_text_atomically(path: Path, encoded: bytes) -> int:
    """Replace ``path`` only after all of its new bytes are safely staged."""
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
    """Return whether a path is metadata or bytecode rather than source."""
    return (
        any(part in _SKIPPED_DIRECTORY_NAMES for part in relative.parts)
        or relative.suffix in _BYTECODE_SUFFIXES
    )


def _refuse_symlink_components(root: Path, relative: PurePosixPath) -> None:
    """Reject a requested path containing an existing symbolic link."""
    current = root
    for part in relative.parts:
        current /= part
        try:
            if current.is_symlink():
                raise WorkspaceError(
                    f"{relative.as_posix()!r} contains a symbolic link and will not be used."
                )
        except OSError as unusable:
            raise WorkspaceError(
                f"{relative.as_posix()!r} could not be resolved safely: {unusable}"
            ) from unusable


def _contained_paths(root: Path) -> Iterator[Path]:
    """Yield every file under one root, in order, following no symbolic link."""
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
