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

import difflib
import hashlib
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

_PARENT_SEGMENT = ".."

_MAX_READ_BYTES = 64_000
_MAX_MANIFEST_TEXT_BYTES = 1_000_000
"""How much of one file a read returns, so a large file cannot fill the context."""

_MAX_LISTED_FILES = 500
"""How many paths one model-facing listing returns, so a large tree cannot fill the context."""

_MAX_SEARCH_BYTES = 32_000_000
_MAX_SEARCH_MATCHES = 200
_MAX_SEARCH_LINE_BYTES = 16_000
"""Bounds that keep a model-requested source search responsive and readable."""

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


@dataclass(frozen=True)
class SearchMatch:
    """One source line containing a search query and its first match column."""

    relative_path: str
    line_number: int
    line: str
    column_number: int = 1


class EntryKind(Enum):
    """A safe workspace entry type represented in a manifest."""

    FILE = "file"
    DIRECTORY = "directory"
    SYMLINK = "symlink"


@dataclass(frozen=True)
class ManifestEntry:
    """Immutable metadata sufficient to detect a workspace change."""

    relative_path: str
    kind: EntryKind
    byte_size: int
    digest: str
    text: str | None


@dataclass(frozen=True)
class WorkspaceManifest:
    """A point-in-time, sorted snapshot of workspace contents."""

    entries: tuple[ManifestEntry, ...]


class DiffKind(Enum):
    """How one workspace path differs from a prior manifest."""

    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    TYPE_CHANGED = "type_changed"


@dataclass(frozen=True)
class WorkspaceChange:
    """A deterministic manifest difference for one path."""

    relative_path: str
    kind: DiffKind
    before: ManifestEntry | None
    after: ManifestEntry | None
    added_lines: int | None = None
    deleted_lines: int | None = None


@dataclass(frozen=True)
class ExactTextEdit:
    """One guarded replacement in a potentially multi-file edit batch."""

    relative_path: str
    old_text: str
    new_text: str
    replace_all: bool = False


@dataclass(frozen=True)
class TextEditResult:
    """The observable result of one replacement in a batch."""

    relative_path: str
    replacements: int
    resulting_bytes: int


@dataclass(frozen=True)
class SearchReport:
    """Bounded search results plus whether the bounds omitted any input."""

    matches: tuple[SearchMatch, ...]
    files_searched: int
    bytes_searched: int
    truncated: bool
    next_start: int | None = None


def _refuse_root_symlink_components(root: Path) -> None:
    """Reject a workspace whose lexical path reaches its directory through a link.

    Checking only ``root.is_symlink()`` is insufficient for a path such as
    ``/mounted-link/workspace``: the final component is an ordinary directory,
    but creating, clearing, or resolving beneath it operates outside the
    lexical authority supplied in ``AGENT_WORKSPACE``.  ``Path.resolve`` cannot
    discover this after the fact because it deliberately follows the link.
    Walk existing components with ``lstat`` instead.  Missing components are
    safe to leave to ``mkdir(parents=True)`` and cannot have existing children.
    """
    lexical = Path(os.path.abspath(os.fspath(root)))
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current /= part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            return
        except OSError as unusable:
            raise WorkspaceError(
                f"The workspace {root} cannot be inspected: {unusable}"
            ) from unusable
        if stat.S_ISLNK(mode):
            raise WorkspaceError(
                f"The workspace {root} passes through symbolic link {current} "
                "and cannot be used."
            )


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
        """Make sure the root exists through no symlink and is a directory.

        A linked root or ancestor is different from a link *inside* a workspace: every
        later call resolves it before checking descendants, meaning operations
        such as ``clear`` could silently modify the link target.  The workspace
        environment variable is an authority boundary, not an instruction to
        follow a path supplied by an untrusted tree, so reject that ambiguity
        before ``mkdir`` can follow it.

        Raises:
            WorkspaceError: If the root or one of its existing ancestors is a
                symbolic link, it is not a directory, or it cannot be created.

        """
        _refuse_root_symlink_components(self._root)
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as unusable:
            raise WorkspaceError(
                f"The workspace {self._root} cannot be used: {unusable}"
            ) from unusable
        # Check again after creation.  This also detects a root or an ancestor
        # replaced between the first check and mkdir.
        _refuse_root_symlink_components(self._root)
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

    def matching_entries(
        self,
        relative_path: str = ".",
        *,
        recursive: bool = True,
        pattern: str | None = None,
    ) -> Iterator[FileEntry]:
        """Yield files under one path, optionally filtered by a shell pattern.

        Unlike :meth:`entries`, this iterator is not silently capped. The tool
        layer uses it to implement explicit result pagination. ``pattern`` is
        matched against each path relative to the requested directory (or the
        file name when the requested path is itself a file). Symbolic links
        and generated metadata retain :meth:`iter_entries`' exclusion rules.
        """
        scope = self.resolve(relative_path)
        if not scope.exists():
            raise WorkspaceError(f"{relative_path!r} does not exist in the workspace.")
        if not scope.is_file() and not scope.is_dir():
            raise WorkspaceError(
                f"{relative_path!r} is not a regular file or directory in the workspace."
            )

        root = self._root.resolve()
        scope_relative = scope.relative_to(root).as_posix()
        scope_is_file = scope.is_file()
        prefix = "" if scope_relative == "." else f"{scope_relative}/"
        for entry in self.iter_entries():
            if scope_is_file:
                if entry.relative_path != scope_relative:
                    continue
                candidate = PurePosixPath(entry.relative_path).name
            else:
                if prefix and not entry.relative_path.startswith(prefix):
                    continue
                candidate = (
                    entry.relative_path[len(prefix) :] if prefix else entry.relative_path
                )
                if not recursive and "/" in candidate:
                    continue
            if pattern is not None and not fnmatchcase(candidate, pattern):
                continue
            yield entry

    def is_empty(self) -> bool:
        """Report whether the tree holds no file worth improving on."""
        return next(self.iter_entries(), None) is None

    def read_text(
        self,
        relative_path: str,
        *,
        max_bytes: int = _MAX_READ_BYTES,
        start_line: int | None = None,
        line_count: int | None = None,
    ) -> str:
        """Return bounded text, optionally selecting a line window.

        A line window lets a model inspect a search result deep in a large file
        without transferring everything before it.  The byte bound still
        applies to the selected window.
        """
        path = self.resolve(relative_path)
        if not path.is_file():
            raise WorkspaceError(f"{relative_path!r} is not a file in the workspace.")
        if (start_line is None) != (line_count is None):
            raise WorkspaceError("start_line and line_count must be supplied together.")
        if start_line is not None and (start_line < 1 or line_count is None or line_count < 1):
            raise WorkspaceError("Line windows require positive integers.")
        try:
            if start_line is None:
                content = path.read_bytes()
                selected = content[:max_bytes]
                truncated = len(content) > max_bytes
                marker = f"... [truncated at {max_bytes} bytes]"
            else:
                chunks: list[bytes] = []
                selected_size = 0
                truncated = False
                with path.open("rb") as source:
                    for number, line in enumerate(source, 1):
                        if number < start_line:
                            continue
                        if number >= start_line + line_count:
                            break
                        remaining = max_bytes - selected_size
                        if len(line) > remaining:
                            chunks.append(line[: max(remaining, 0)])
                            truncated = True
                            break
                        chunks.append(line)
                        selected_size += len(line)
                selected = b"".join(chunks)
                marker = "... [selected line window truncated]"
        except OSError as unreadable:
            raise WorkspaceError(
                f"{relative_path!r} could not be read: {unreadable}"
            ) from unreadable
        text = selected.decode("utf-8", errors="replace")
        if truncated:
            return f"{text}\n{marker}"
        return text

    def read_bytes(self, relative_path: str, *, max_bytes: int) -> bytes:
        """Read a binary workspace file, refusing it rather than truncating it.

        Binary document formats cannot be meaningfully truncated.  Callers choose
        an explicit bound appropriate to their parser; checking the size first also
        avoids an accidental unbounded allocation.
        """
        path = self.resolve(relative_path)
        if not path.is_file():
            raise WorkspaceError(f"{relative_path!r} is not a file in the workspace.")
        if max_bytes < 1:
            raise WorkspaceError("Binary read limit must be positive.")
        try:
            size = path.stat().st_size
            if size > max_bytes:
                raise WorkspaceError(
                    f"{relative_path!r} is too large ({size} bytes; limit {max_bytes})."
                )
            content = path.read_bytes()
        except WorkspaceError:
            raise
        except OSError as unreadable:
            raise WorkspaceError(
                f"{relative_path!r} could not be read: {unreadable}"
            ) from unreadable
        if len(content) > max_bytes:
            # The file may have grown between stat and read.
            raise WorkspaceError(
                f"{relative_path!r} grew beyond the {max_bytes}-byte binary read limit."
            )
        return content

    def apply_text_edits(
        self, edits: Sequence[ExactTextEdit]
    ) -> tuple[TextEditResult, ...]:
        """Preflight and apply an ordered batch of guarded text replacements.

        Edits to the same file are evaluated in order against the preceding
        edit's result.  Every path, UTF-8 decode, and occurrence guard is
        checked before any write occurs, so a stale edit cannot leave half of
        a cross-file refactor behind.  Writes use the same atomic replacement
        as :meth:`replace_text`; if a later write fails, earlier writes are
        restored on a best-effort basis and any rollback failure is reported
        explicitly rather than hidden.
        """
        if not edits:
            raise WorkspaceError("At least one text edit is required.")

        originals: dict[Path, str] = {}
        updated: dict[Path, str] = {}
        path_order: list[Path] = []
        prepared: list[tuple[ExactTextEdit, Path, int]] = []

        # Resolve and transform entirely in memory before touching the tree.
        for index, edit in enumerate(edits, 1):
            if not edit.old_text:
                raise WorkspaceError(f"Edit {index} has empty old_text.")
            path = self.resolve(edit.relative_path)
            if not path.is_file():
                raise WorkspaceError(
                    f"Edit {index}: {edit.relative_path!r} is not a file in the workspace."
                )
            if path not in originals:
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeError) as unreadable:
                    raise WorkspaceError(
                        f"Edit {index}: {edit.relative_path!r} could not be read as "
                        f"UTF-8 text: {unreadable}"
                    ) from unreadable
                originals[path] = text
                updated[path] = text
                path_order.append(path)

            current = updated[path]
            occurrences = current.count(edit.old_text)
            if occurrences == 0:
                raise WorkspaceError(
                    f"Edit {index}: old_text was not found in {edit.relative_path!r}; "
                    "no files were changed."
                )
            if occurrences > 1 and not edit.replace_all:
                raise WorkspaceError(
                    f"Edit {index}: old_text occurs {occurrences} times in "
                    f"{edit.relative_path!r}; include more context or set "
                    "replace_all to true. No files were changed."
                )
            count = occurrences if edit.replace_all else 1
            updated[path] = current.replace(
                edit.old_text, edit.new_text, -1 if edit.replace_all else 1
            )
            prepared.append((edit, path, count))

        encoded = {path: text.encode("utf-8") for path, text in updated.items()}
        committed: list[Path] = []
        try:
            for path in path_order:
                if updated[path] == originals[path]:
                    continue
                _replace_text_atomically(path, encoded[path])
                committed.append(path)
        except (OSError, UnicodeError, WorkspaceError) as unwritable:
            rollback_errors: list[str] = []
            for path in reversed(committed):
                try:
                    _replace_text_atomically(path, originals[path].encode("utf-8"))
                except (OSError, UnicodeError, WorkspaceError) as rollback_error:
                    rollback_errors.append(f"{path.name}: {rollback_error}")
            if rollback_errors:
                raise WorkspaceError(
                    "Batch edit failed and rollback was incomplete; inspect the workspace. "
                    + "; ".join(rollback_errors)
                ) from unwritable
            raise WorkspaceError(
                f"Batch edit could not be committed; earlier writes were rolled back: {unwritable}"
            ) from unwritable

        final_sizes = {path: len(data) for path, data in encoded.items()}
        return tuple(
            TextEditResult(edit.relative_path, count, final_sizes[path])
            for edit, path, count in prepared
        )

    def replace_text(
        self,
        relative_path: str,
        old_text: str,
        new_text: str,
        *,
        replace_all: bool = False,
    ) -> tuple[int, int]:
        """Replace exact text in a file atomically.

        By default the old text must occur exactly once.  This makes a stale or
        underspecified model edit fail instead of silently changing the wrong
        location.  ``replace_all`` is explicit because broad replacement is
        occasionally useful but should never happen by accident.

        Returns:
            A pair of the number of replacements and bytes in the resulting file.
        """
        if not old_text:
            raise WorkspaceError("The text to replace must not be empty.")
        path = self.resolve(relative_path)
        if not path.is_file():
            raise WorkspaceError(f"{relative_path!r} is not a file in the workspace.")
        try:
            original = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as unreadable:
            raise WorkspaceError(
                f"{relative_path!r} could not be read as UTF-8 text: {unreadable}"
            ) from unreadable
        occurrences = original.count(old_text)
        if occurrences == 0:
            raise WorkspaceError(
                f"The requested old text was not found in {relative_path!r}; "
                "read the current file and retry with an exact excerpt."
            )
        if occurrences > 1 and not replace_all:
            raise WorkspaceError(
                f"The requested old text occurs {occurrences} times in {relative_path!r}; "
                "include more surrounding context or set replace_all to true."
            )
        count = occurrences if replace_all else 1
        updated = original.replace(old_text, new_text, -1 if replace_all else 1)
        try:
            encoded = updated.encode("utf-8")
            written = _replace_text_atomically(path, encoded)
        except (OSError, UnicodeError) as unwritable:
            raise WorkspaceError(
                f"{relative_path!r} could not be edited: {unwritable}"
            ) from unwritable
        return count, written

    def search_text(
        self,
        query: str,
        *,
        relative_path: str = ".",
        case_sensitive: bool = True,
        regex: bool = False,
        path_pattern: str | None = None,
        start: int = 1,
        max_results: int = _MAX_SEARCH_MATCHES,
    ) -> SearchReport:
        """Find text in a file or subtree with filtering and pagination.

        Search remains line-oriented and strictly bounded. ``start`` counts
        matching lines, so callers can resume full result pages. Regex syntax
        is opt-in; ordinary queries retain their exact literal semantics.
        """
        if not query:
            raise WorkspaceError("A non-empty search query is required.")
        if start < 1 or max_results < 1 or max_results > _MAX_SEARCH_MATCHES:
            raise WorkspaceError(
                f"Search start and max_results must be positive; max_results cannot exceed {_MAX_SEARCH_MATCHES}."
            )
        if path_pattern == "":
            raise WorkspaceError("Search path_pattern must not be empty.")
        try:
            expression = re.compile(
                query if regex else re.escape(query),
                0 if case_sensitive else re.IGNORECASE,
            )
        except re.error as invalid:
            raise WorkspaceError(f"Invalid search regular expression: {invalid}") from invalid

        target = self.resolve(relative_path)
        if target.is_file():
            candidates: Iterator[Path] = iter((target,))
        elif target.is_dir():
            candidates = _contained_paths(target)
        else:
            raise WorkspaceError(
                f"{relative_path!r} is not a file or directory in the workspace."
            )

        root = self._root.resolve()
        matches: list[SearchMatch] = []
        matching_lines = 0
        files_searched = 0
        bytes_searched = 0
        truncated = False
        next_start: int | None = None
        for path in candidates:
            relative = path.relative_to(root)
            if _is_skipped(relative):
                continue
            if path_pattern is not None and not relative.match(path_pattern):
                continue
            if bytes_searched >= _MAX_SEARCH_BYTES:
                truncated = True
                break
            files_searched += 1
            try:
                with path.open("rb") as source:
                    for line_number, raw_line in enumerate(source, 1):
                        remaining = _MAX_SEARCH_BYTES - bytes_searched
                        if remaining <= 0:
                            truncated = True
                            break
                        consumed = min(len(raw_line), remaining)
                        bytes_searched += consumed
                        searchable = raw_line[: min(consumed, _MAX_SEARCH_LINE_BYTES)].decode(
                            "utf-8", errors="replace"
                        )
                        found = expression.search(searchable)
                        if found is not None:
                            matching_lines += 1
                            if matching_lines >= start:
                                if len(matches) == max_results:
                                    truncated = True
                                    next_start = start + len(matches)
                                    break
                                matches.append(
                                    SearchMatch(
                                        relative.as_posix(),
                                        line_number,
                                        searchable.rstrip("\r\n")[:500],
                                        found.start() + 1,
                                    )
                                )
                        if consumed < len(raw_line):
                            truncated = True
                            break
            except OSError as unreadable:
                raise WorkspaceError(
                    f"{relative.as_posix()!r} could not be searched: {unreadable}"
                ) from unreadable
            if truncated:
                break
        return SearchReport(
            tuple(matches), files_searched, bytes_searched, truncated, next_start
        )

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

    def write_bytes(self, relative_path: str, content: bytes) -> int:
        """Atomically write trusted tool-produced bytes inside the workspace.

        Binary content is deliberately not exposed as a general model argument;
        adapters such as the bounded downloader use this without a lossy base64
        round trip through model context.
        """
        if not isinstance(content, bytes):
            raise WorkspaceError("Binary file content must be bytes.")
        path = self.resolve(relative_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return _replace_text_atomically(path, content)
        except OSError as unwritable:
            raise WorkspaceError(
                f"{relative_path!r} could not be written: {unwritable}"
            ) from unwritable

    def install_tree(
        self,
        destination: str,
        files: Iterable[tuple[str, bytes, int]],
        directories: Iterable[str] = (),
    ) -> tuple[int, int]:
        """Atomically install a validated file tree at a new destination.

        All content is first written into a private staging directory on the
        workspace filesystem. The destination must not already exist and only
        becomes visible after every file has been written successfully.
        """
        path = self.resolve(destination)
        root = self._root.resolve()
        if path == root:
            raise WorkspaceError("A tree cannot replace the workspace itself.")
        if os.path.lexists(path):
            raise WorkspaceError(f"Destination {destination!r} already exists.")

        staged = Path(tempfile.mkdtemp(prefix=".archive-install-", dir=root))
        published = False
        file_count = 0
        total_bytes = 0
        try:
            for relative in directories:
                member = _safe_tree_member(relative)
                (staged / Path(*member.parts)).mkdir(parents=True, exist_ok=True)
            for relative, content, mode in files:
                member = _safe_tree_member(relative)
                if not isinstance(content, bytes):
                    raise WorkspaceError("Installed tree content must be bytes.")
                target = staged / Path(*member.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with target.open("xb") as output:
                        output.write(content)
                        output.flush()
                        os.fsync(output.fileno())
                    os.chmod(target, (mode & 0o777) | 0o600)
                except FileExistsError as collision:
                    raise WorkspaceError(
                        f"Installed tree has conflicting path {relative!r}."
                    ) from collision
                file_count += 1
                total_bytes += len(content)

            path.parent.mkdir(parents=True, exist_ok=True)
            # Re-run containment/link checks after creating parents and before
            # publication, narrowing the opportunity for a command-created link
            # to redirect the rename.
            path = self.resolve(destination)
            if os.path.lexists(path):
                raise WorkspaceError(f"Destination {destination!r} already exists.")
            os.replace(staged, path)
            published = True
            return file_count, total_bytes
        except WorkspaceError:
            raise
        except OSError as unwritable:
            raise WorkspaceError(
                f"Archive tree could not be installed at {destination!r}: {unwritable}"
            ) from unwritable
        finally:
            if not published:
                shutil.rmtree(staged, ignore_errors=True)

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

    def snapshot(self, relative_path: str = ".") -> WorkspaceManifest:
        """Capture a deterministic manifest of regular files without following links.

        Small UTF-8 files retain text so a later diff can report exact line
        counts. Larger or binary files retain only size and a content hash.
        """
        scope = self.resolve(relative_path)
        root = self._root.resolve()
        scope_name = scope.relative_to(root).as_posix()
        prefix = "" if scope_name == "." else scope_name.rstrip("/") + "/"
        entries: list[ManifestEntry] = []
        for file_entry in self.iter_entries():
            name = file_entry.relative_path
            if prefix and name != scope_name and not name.startswith(prefix):
                continue
            path = self.resolve(name)
            digest = hashlib.sha256()
            retained = bytearray() if file_entry.byte_size <= _MAX_MANIFEST_TEXT_BYTES else None
            try:
                with path.open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        if retained is not None:
                            retained.extend(chunk)
            except OSError as error:
                raise WorkspaceError(f"Could not snapshot {name!r}: {error}") from error
            text: str | None = None
            if retained is not None:
                try:
                    text = bytes(retained).decode("utf-8")
                except UnicodeDecodeError:
                    pass
            entries.append(
                ManifestEntry(name, EntryKind.FILE, file_entry.byte_size, digest.hexdigest(), text)
            )
        return WorkspaceManifest(tuple(entries))

    def diff(
        self, baseline: WorkspaceManifest, relative_path: str = "."
    ) -> tuple[WorkspaceChange, ...]:
        """Compare current files with a prior manifest, optionally within one scope."""
        scope = self.resolve(relative_path)
        scope_name = scope.relative_to(self._root.resolve()).as_posix()
        prefix = "" if scope_name == "." else scope_name.rstrip("/") + "/"

        def in_scope(name: str) -> bool:
            return not prefix or name == scope_name or name.startswith(prefix)

        before = {
            item.relative_path: item for item in baseline.entries if in_scope(item.relative_path)
        }
        after = {
            item.relative_path: item
            for item in self.snapshot().entries
            if in_scope(item.relative_path)
        }
        changes: list[WorkspaceChange] = []
        for path in sorted(before.keys() | after.keys()):
            old = before.get(path)
            new = after.get(path)
            if old is None:
                changes.append(WorkspaceChange(path, DiffKind.ADDED, None, new))
            elif new is None:
                changes.append(WorkspaceChange(path, DiffKind.DELETED, old, None))
            elif old.kind is not new.kind:
                changes.append(WorkspaceChange(path, DiffKind.TYPE_CHANGED, old, new))
            elif old.digest != new.digest or old.byte_size != new.byte_size:
                added: int | None = None
                deleted: int | None = None
                if old.text is not None and new.text is not None:
                    matcher = difflib.SequenceMatcher(
                        None, old.text.splitlines(), new.text.splitlines(), autojunk=False
                    )
                    added = deleted = 0
                    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                        if tag in {"replace", "delete"}:
                            deleted += i2 - i1
                        if tag in {"replace", "insert"}:
                            added += j2 - j1
                changes.append(
                    WorkspaceChange(path, DiffKind.MODIFIED, old, new, added, deleted)
                )
        return tuple(changes)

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


def _safe_tree_member(relative: str) -> PurePosixPath:
    """Defensively validate a staged-tree member supplied by an adapter."""
    if not isinstance(relative, str) or not relative or "\x00" in relative or "\\" in relative:
        raise WorkspaceError("Installed tree contains an invalid relative path.")
    member = PurePosixPath(relative)
    if (
        member.is_absolute()
        or any(part in ("", ".", "..") for part in member.parts)
        or member.as_posix() != relative
    ):
        raise WorkspaceError(f"Installed tree path {relative!r} is not normalized and relative.")
    return member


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
