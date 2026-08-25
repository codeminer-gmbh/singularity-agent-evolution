"""The one directory this agent may read and write.

Every file operation the model asks for goes through this class, and every path
it names is resolved against one root and refused if it leaves it. That is the
whole containment story: the tools cannot be talked into touching the agent's
own image, and a model that asks for ``../../etc/passwd`` gets an error message
rather than a file.

Walking the tree obeys the same boundary. A symbolic link is never followed and
never listed, so a link a command dropped in the workspace cannot make this
class read, hash or publish a byte from outside it.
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
        """Hold the root every path is resolved against one root.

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
        """Make sure the root exists, is a real directory, and is not a link.

        A linked root is different from a link *inside* a workspace: every
        later call resolves it before checking descendants, meaning operations
        such as ``clear`` could silently modify the link target.  The workspace
        environment variable is an authority boundary, not an instruction to
        follow a path supplied by an untrusted tree, so reject that ambiguity
        before ``mkdir`` can follow it.

        Raises:
            WorkspaceError: If the root exists as something other than a real
                directory, is a symbolic link, or cannot be created.

        """
        if self._root.is_symlink():
            raise WorkspaceError(
                f"The workspace {self._root} is a symbolic link and cannot be used."
            )
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as unusable:
            raise WorkspaceError(
                f"The workspace {self._root} cannot be used: {unusable}"
            ) from unusable
        # Check again after creation: apart from documenting the invariant, it
        # avoids accepting a root replaced between the first check and mkdir.
        if self._root.is_symlink():
            raise WorkspaceError(
                f"The workspace {self._root} is a symbolic link and cannot be used."
            )
        if not self._root.is_dir():
            raise WorkspaceError(f"The workspace {self._root} is not a directory.")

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
        views. A directory that cannot be traversed is an inspection failure,
        not an absent directory: silently omitting it could make validation
        approve a successor whose build input was never checked.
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
                f"{relative_path!r} could not be removed: {undeletable}"
            ) from undeletable

    def copy_tree_from(self, source: Path) -> int:
        """Copy eligible source files into the workspace, returning their count."""
        source_root = source.resolve()
        if not source_root.is_dir():
            raise WorkspaceError(f"The source {source} is not a directory.")
        copied = 0
        for path in _contained_paths(source_root):
            relative = path.relative_to(source_root)
            if _is_skipped(relative):
                continue
            target = self.resolve(relative.as_posix())
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            except OSError as uncopyable:
                raise WorkspaceError(
                    f"{relative.as_posix()!r} could not be copied: {uncopyable}"
                ) from uncopyable
            copied += 1
        return copied

    def replace_tree_from(self, source: Path) -> int:
        """Replace this tree with a fully staged copy of ``source``.

        Unlike ``clear`` followed by :meth:`copy_tree_from`, this never exposes
        a partially copied source at the workspace path.  That matters when an
        improvement must restore a rejected candidate: an I/O failure while
        copying must leave either the candidate or the original source intact,
        rather than an empty (and unbuildable) directory.

        The staging directory and the short-lived holding directory are made
        beside the workspace, so the renames stay on one filesystem.  A failed
        final rename is rolled back when possible.
        """
        root = self._root.resolve()
        parent = root.parent
        try:
            stage_path = Path(tempfile.mkdtemp(prefix=f".{root.name}.stage-", dir=parent))
        except OSError as unstaged:
            raise WorkspaceError(
                f"Could not create a staging directory beside {self._root}: {unstaged}"
            ) from unstaged

        installed = False
        holding: Path | None = None
        try:
            staged = Workspace(stage_path)
            # The directory is already present, but retain the same invariant
            # checks as every other workspace before writing into it.
            staged.prepare()
            copied = staged.copy_tree_from(source)

            holding = Path(tempfile.mkdtemp(prefix=f".{root.name}.hold-", dir=parent))
            previous = holding / "previous"
            try:
                os.replace(root, previous)
                try:
                    os.replace(stage_path, root)
                    installed = True
                except OSError:
                    # The destination name is absent after the first rename.
                    # Put the previous complete tree back before reporting the
                    # failed replacement; preserving it is more important than
                    # preserving the staged copy.
                    os.replace(previous, root)
                    raise
            except OSError as unreplaced:
                raise WorkspaceError(
                    f"The workspace could not be replaced with the staged source: {unreplaced}"
                ) from unreplaced
            return copied
        finally:
            # Never remove stage_path after it became the live workspace.
            if not installed:
                shutil.rmtree(stage_path, ignore_errors=True)
            # If rollback itself failed, ``previous`` is the only intact
            # source tree left.  Leave the holding directory for recovery
            # instead of silently deleting that last copy.
            if holding is not None and (installed or not (holding / "previous").exists()):
                shutil.rmtree(holding, ignore_errors=True)

    def clear(self) -> None:
        """Remove every eligible and ineligible child of the workspace root."""
        try:
            children = tuple(self._root.iterdir())
        except OSError as uncleareable:
            raise WorkspaceError(
                f"The workspace {self._root} could not be cleared: {uncleareable}"
            ) from uncleareable
        for child in children:
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except OSError as undeletable:
                raise WorkspaceError(
                    f"{child.name!r} could not be removed: {undeletable}"
                ) from undeletable

    def digest(self) -> str:
        """Return a stable digest of every eligible source file."""
        digest = hashlib.sha256()
        for entry in self.iter_entries():
            digest.update(entry.relative_path.encode("utf-8"))
            digest.update(b"\0")
            try:
                with self.resolve(entry.relative_path).open("rb") as source:
                    for block in iter(lambda: source.read(64 * 1024), b""):
                        digest.update(block)
            except OSError as unreadable:
                raise WorkspaceError(
                    f"{entry.relative_path!r} could not be digested: {unreadable}"
                ) from unreadable
            digest.update(b"\0")
        return digest.hexdigest()


def _contained_paths(root: Path) -> Iterator[Path]:
    """Yield regular files below root without following symbolic links.

    ``os.walk`` otherwise treats a permission or I/O error as an empty
    directory. That is suitable for a best-effort search, but never for copying
    source or deciding a complete successor is valid, so its error callback is
    made fail-closed here.
    """
    for parent, directories, filenames in os.walk(
        root, followlinks=False, onerror=_walk_error
    ):
        base = Path(parent)
        directories[:] = sorted(
            name for name in directories if not (base / name).is_symlink()
        )
        for name in sorted(filenames):
            path = base / name
            try:
                mode = path.lstat().st_mode
            except OSError as unreadable:
                raise WorkspaceError(f"{path!s} could not be inspected: {unreadable}") from unreadable
            if stat.S_ISREG(mode):
                yield path


def _walk_error(error: OSError) -> None:
    """Turn an ``os.walk`` traversal failure into a workspace failure."""
    location = error.filename or "a workspace directory"
    raise WorkspaceError(f"{location} could not be traversed: {error}") from error


def _is_skipped(relative: Path) -> bool:
    """Return whether this source-relative path is intentionally excluded."""
    return (
        any(part in _SKIPPED_DIRECTORY_NAMES for part in relative.parts)
        or relative.suffix in _BYTECODE_SUFFIXES
    )


def _refuse_symlink_components(root: Path, wanted: PurePosixPath) -> None:
    """Raise if any existing component below root is a symbolic link."""
    current = root
    for part in wanted.parts:
        current = current / part
        if current.is_symlink():
            raise WorkspaceError(f"{wanted.as_posix()!r} crosses a symbolic link.")


def _replace_text_atomically(path: Path, content: bytes) -> int:
    """Replace one file with complete UTF-8 bytes, never a partial write.

    The temporary file is created beside its destination, rather than in the
    system temporary directory, because :func:`os.replace` is atomic only when
    both names are on the same filesystem.
    """
    # ``mkstemp`` deliberately creates a private (0600) file.  Replacing an
    # existing executable or otherwise permissioned source file with it would
    # silently change that file's mode, so capture its permission bits first.
    # lstat also refuses a link that appeared after ``resolve`` checked the
    # path; replacing such a link is safe but accepting it would violate this
    # class's no-links invariant.
    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        existing_mode: int | None = None
    else:
        if stat.S_ISLNK(existing.st_mode):
            raise WorkspaceError(f"{path.name!r} is a symbolic link and cannot be replaced.")
        existing_mode = stat.S_IMODE(existing.st_mode)

    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as target:
            if existing_mode is not None:
                os.fchmod(target.fileno(), existing_mode)
            target.write(content)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return len(content)
