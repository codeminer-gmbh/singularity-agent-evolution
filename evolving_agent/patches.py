"""Strict, dependency-free unified-diff preparation.

The parser deliberately supports the useful, portable subset emitted by version
control tools: one or more existing text files with one or more ``@@`` hunks.
It does not guess when context or line numbers are stale.  Parsing and applying
hunks happens entirely in memory; the workspace layer performs the eventual
transactional commit.
"""

from collections.abc import Callable
from dataclasses import dataclass
import re


class PatchError(Exception):
    """A unified diff is malformed, unsupported, or stale."""


@dataclass(frozen=True)
class PatchedFile:
    """One fully preflighted file transformation."""

    path: str
    original: str
    updated: str
    hunks: int


_HUNK = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?\n?$"
)
_IGNORABLE_PREFIXES = ("diff --git ", "index ", "new file mode ", "deleted file mode ")


def prepare_unified_diff(
    patch: str, read_text: Callable[[str], str]
) -> tuple[PatchedFile, ...]:
    """Parse and preflight a unified diff against existing UTF-8 files.

    File creation, deletion, renames, binary patches, and mode-only changes are
    rejected explicitly.  Those less common operations already have clearer
    whole-file tools; keeping this operation update-only lets its multi-file
    commit remain guarded and transactional.
    """
    if not patch.strip():
        raise PatchError("The unified diff is blank.")
    lines = patch.splitlines(keepends=True)
    position = 0
    # Keep one eventual replacement per path while allowing concatenated diffs
    # to update that path in several sections. Each later section is evaluated
    # against the preceding section's in-memory result, preserving patch order
    # without weakening the final whole-file stale-content guard.
    results_by_path: dict[str, PatchedFile] = {}
    path_order: list[str] = []

    while position < len(lines):
        line = lines[position]
        if not line.strip() or line.startswith(_IGNORABLE_PREFIXES):
            position += 1
            continue
        if line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            raise PatchError("Binary patches are not supported.")
        if not line.startswith("--- "):
            raise PatchError(
                f"Expected a '---' file header at patch line {position + 1}."
            )
        old_path = _header_path(line, position + 1)
        position += 1
        if position >= len(lines) or not lines[position].startswith("+++ "):
            raise PatchError(f"Missing '+++' header after patch line {position}.")
        new_path = _header_path(lines[position], position + 1)
        position += 1
        if old_path == "/dev/null" or new_path == "/dev/null":
            raise PatchError(
                "File creation and deletion are not supported by apply_patch; "
                "use write_file or delete_path."
            )
        old_path = _clean_path(old_path)
        new_path = _clean_path(new_path)
        if old_path != new_path:
            raise PatchError("Renames are not supported by apply_patch.")
        previous = results_by_path.get(old_path)
        original = previous.updated if previous is not None else read_text(old_path)
        source_lines = original.splitlines(keepends=True)
        output: list[str] = []
        source_position = 0
        hunk_count = 0

        while position < len(lines) and lines[position].startswith("@@ "):
            header_line = position + 1
            match = _HUNK.match(lines[position])
            if match is None:
                raise PatchError(f"Malformed hunk header at patch line {header_line}.")
            old_start, old_count, new_start, new_count = _hunk_numbers(match)
            position += 1
            old_block: list[str] = []
            new_block: list[str] = []
            old_seen = new_seen = 0

            while old_seen < old_count or new_seen < new_count:
                if position >= len(lines):
                    raise PatchError(f"Unexpected end of hunk at patch line {header_line}.")
                body = lines[position]
                if not body or body[0] not in " +-":
                    raise PatchError(
                        f"Invalid hunk body marker at patch line {position + 1}."
                    )
                content = body[1:]
                marker = body[0]
                if marker in " -":
                    old_block.append(content)
                    old_seen += 1
                if marker in " +":
                    new_block.append(content)
                    new_seen += 1
                if old_seen > old_count or new_seen > new_count:
                    raise PatchError(
                        f"Hunk at patch line {header_line} contains more lines than declared."
                    )
                position += 1
                if position < len(lines) and lines[position].startswith(
                    "\\ No newline at end of file"
                ):
                    if marker in " -":
                        _remove_final_newline(old_block)
                    if marker in " +":
                        _remove_final_newline(new_block)
                    position += 1

            if old_seen != old_count or new_seen != new_count:
                raise PatchError(
                    f"Hunk at patch line {header_line} declares {old_count} old/"
                    f"{new_count} new lines but contains {old_seen}/{new_seen}."
                )
            # For a zero-length range, the header names the line *before* the
            # insertion/deletion point; non-empty ranges name their first line.
            target = old_start if old_count == 0 else old_start - 1
            new_target = new_start if new_count == 0 else new_start - 1
            generated_target = len(output) + (target - source_position)
            if target < source_position:
                raise PatchError(f"Overlapping or out-of-order hunk at patch line {header_line}.")
            if new_target != generated_target:
                raise PatchError(
                    f"Hunk at patch line {header_line} has inconsistent new line "
                    f"number {new_start}."
                )
            if source_lines[target : target + old_count] != old_block:
                raise PatchError(
                    f"Hunk at patch line {header_line} does not match {old_path!r} "
                    f"at old line {old_start}; no files were changed."
                )
            output.extend(source_lines[source_position:target])
            output.extend(new_block)
            source_position = target + old_count
            hunk_count += 1

        if hunk_count == 0:
            raise PatchError(f"File section for {old_path!r} has no hunks.")
        output.extend(source_lines[source_position:])
        updated = "".join(output)
        if updated == original:
            raise PatchError(f"Patch makes no change to {old_path!r}.")
        if previous is None:
            results_by_path[old_path] = PatchedFile(
                old_path, original, updated, hunk_count
            )
            path_order.append(old_path)
        else:
            results_by_path[old_path] = PatchedFile(
                old_path,
                previous.original,
                updated,
                previous.hunks + hunk_count,
            )

    if not path_order:
        raise PatchError("The unified diff contains no file updates.")
    return tuple(results_by_path[path] for path in path_order)


def _header_path(line: str, line_number: int) -> str:
    value = line[4:].rstrip("\r\n")
    # GNU diff may append a timestamp separated by a tab.  Spaces are valid in
    # paths, so only the standardized tab separator is stripped.
    value = value.split("\t", 1)[0]
    if not value:
        raise PatchError(f"Blank file path at patch line {line_number}.")
    return value


def _clean_path(path: str) -> str:
    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]
    if not path or path.startswith("/"):
        raise PatchError(f"Patch path {path!r} is not workspace-relative.")
    return path


def _hunk_numbers(match: re.Match[str]) -> tuple[int, int, int, int]:
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    if old_start == 0 and old_count != 0:
        raise PatchError("Old hunk line zero must have a zero line count.")
    if new_start == 0 and new_count != 0:
        raise PatchError("New hunk line zero must have a zero line count.")
    return old_start, old_count, new_start, new_count


def _remove_final_newline(block: list[str]) -> None:
    """Apply a no-newline marker to a block if its latest side has a line."""
    if block:
        if block[-1].endswith("\n"):
            block[-1] = block[-1][:-1]
            if block[-1].endswith("\r"):
                block[-1] = block[-1][:-1]
