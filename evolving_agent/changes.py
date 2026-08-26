"""Reviewable workspace changes relative to the start of a tool session.

A model can edit through several different paths (including arbitrary commands),
so recording operations in individual write tools is incomplete.  This module
instead snapshots the initial tree and compares it with the tree on demand.
The snapshot is deliberately bounded: source-sized files get useful unified
diffs while large datasets are identified without being copied into memory.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import PurePosixPath

from evolving_agent.workspace import Workspace, WorkspaceError

_MAX_SNAPSHOT_FILES = 10_000
_MAX_SNAPSHOT_BYTES = 24_000_000
_MAX_FILE_BYTES = 2_000_000
_MAX_RENDERED_CHARACTERS = 1_000_000


@dataclass(frozen=True)
class _InitialFile:
    size: int
    content: bytes | None


@dataclass(frozen=True)
class ChangeReport:
    """A rendered diff and metadata about bounds that reduced its fidelity."""

    text: str
    changed_files: int
    incomplete_snapshot: bool
    rendering_truncated: bool


class WorkspaceSnapshot:
    """The bounded initial state used to review all subsequent mutations."""

    def __init__(
        self,
        workspace: Workspace,
        files: dict[str, _InitialFile],
        *,
        incomplete: bool,
    ) -> None:
        self._workspace = workspace
        self._files = files
        self._incomplete = incomplete

    @classmethod
    def capture(cls, workspace: Workspace) -> WorkspaceSnapshot:
        """Capture initial regular files without letting large trees consume RAM."""
        files: dict[str, _InitialFile] = {}
        retained = 0
        incomplete = False
        for index, entry in enumerate(workspace.iter_entries()):
            if index >= _MAX_SNAPSHOT_FILES:
                incomplete = True
                break
            content: bytes | None = None
            if (
                entry.byte_size <= _MAX_FILE_BYTES
                and retained + entry.byte_size <= _MAX_SNAPSHOT_BYTES
            ):
                content = workspace.read_bytes(
                    entry.relative_path, max_bytes=_MAX_FILE_BYTES
                )
                retained += len(content)
            else:
                incomplete = True
            files[entry.relative_path] = _InitialFile(entry.byte_size, content)
        return cls(workspace, files, incomplete=incomplete)

    def compare(self, relative_path: str = ".") -> ChangeReport:
        """Return unified text diffs and binary/large-file change summaries."""
        scope = self._scope(relative_path)
        current: dict[str, tuple[int, bytes | None]] = {}
        incomplete = self._incomplete
        for index, entry in enumerate(self._workspace.iter_entries()):
            if index >= _MAX_SNAPSHOT_FILES:
                incomplete = True
                break
            if not _in_scope(entry.relative_path, scope):
                continue
            content: bytes | None = None
            if entry.byte_size <= _MAX_FILE_BYTES:
                content = self._workspace.read_bytes(
                    entry.relative_path, max_bytes=_MAX_FILE_BYTES
                )
            else:
                incomplete = True
            current[entry.relative_path] = (entry.byte_size, content)

        initial = {
            path: state
            for path, state in self._files.items()
            if _in_scope(path, scope)
        }
        pieces: list[str] = []
        changed = 0
        rendered_size = 0
        rendering_truncated = False
        for path in sorted(set(initial) | set(current)):
            before = initial.get(path)
            after = current.get(path)
            piece = _render_change(path, before, after)
            if piece is None:
                continue
            changed += 1
            if rendered_size + len(piece) > _MAX_RENDERED_CHARACTERS:
                rendering_truncated = True
                continue
            pieces.append(piece)
            rendered_size += len(piece)

        if changed == 0:
            text = "No workspace changes since this tool session started."
        else:
            text = "".join(pieces).rstrip("\n")
        return ChangeReport(text, changed, incomplete, rendering_truncated)

    def _scope(self, relative_path: str) -> str:
        # Resolve performs all containment and symlink checks.  A deleted path is
        # valid here because review must still be able to show its deletion.
        resolved = self._workspace.resolve(relative_path)
        root = self._workspace.root.resolve()
        scope = resolved.relative_to(root).as_posix()
        return "." if scope in ("", ".") else PurePosixPath(scope).as_posix()


def _in_scope(path: str, scope: str) -> bool:
    return scope == "." or path == scope or path.startswith(f"{scope}/")


def _render_change(
    path: str,
    before: _InitialFile | None,
    after: tuple[int, bytes | None] | None,
) -> str | None:
    if before is None and after is not None:
        after_size, after_content = after
        return _content_diff(path, None, after_content, after_size, "added")
    if before is not None and after is None:
        return _content_diff(path, before.content, None, before.size, "deleted")
    if before is None or after is None:  # pragma: no cover - narrowed above
        return None

    after_size, after_content = after
    if before.content is None or after_content is None:
        # For an intentionally unretained file, size is the only safe signal we
        # have.  Do not claim a same-sized large file is unchanged; explain that
        # its content was outside the snapshot bound in the report footer.
        if before.size == after_size:
            return None
        return (
            f"Large/binary file changed: {path} "
            f"({before.size} -> {after_size} bytes)\n"
        )
    if before.content == after_content:
        return None
    return _content_diff(path, before.content, after_content, after_size, "modified")


def _content_diff(
    path: str,
    before: bytes | None,
    after: bytes | None,
    observed_size: int,
    action: str,
) -> str:
    old_text = _utf8(before)
    new_text = _utf8(after)
    if (before is not None and old_text is None) or (
        after is not None and new_text is None
    ):
        return f"Binary file {action}: {path} ({observed_size} bytes)\n"

    old_lines = [] if old_text is None else old_text.splitlines(keepends=True)
    new_lines = [] if new_text is None else new_text.splitlines(keepends=True)
    # lineterm keeps headers readable even for files whose last line has no LF.
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile="/dev/null" if before is None else f"a/{path}",
        tofile="/dev/null" if after is None else f"b/{path}",
        lineterm="\n",
    )
    rendered = "".join(diff)
    if rendered and not rendered.endswith("\n"):
        rendered += "\n"
    return rendered or f"File {action}: {path} ({observed_size} bytes)\n"


def _utf8(content: bytes | None) -> str | None:
    if content is None:
        return None
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None
