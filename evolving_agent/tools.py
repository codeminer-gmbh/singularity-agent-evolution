"""The capabilities this agent has: reading, writing and running things.

The tools are declared here, once, as data — a name, a description and a JSON
Schema for the arguments — and are implemented against the workspace and the
command runner. The MCP server publishes exactly this list, so what a model is
told it can do and what the agent can actually do cannot drift apart.

Every failure is a :class:`ToolFailureError` carrying a sentence the model can act
on. That is the difference between a tool that teaches and one that merely
refuses: "that path leaves the workspace" gets a corrected second attempt, an
unhandled exception ends the run.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

from evolving_agent.commands import CommandRunner
from evolving_agent.workspace import Workspace, WorkspaceError

_MAX_LISTING_CHARACTERS = 8_000
_MAX_SEARCH_FILE_BYTES = 1_000_000
_MAX_SEARCH_RESULTS = 200


class ToolFailureError(Exception):
    """A tool could not do what it was asked, for a reason worth reporting."""


@dataclass(frozen=True)
class ToolDefinition:
    """One capability, as it is published to a model."""

    name: str
    description: str
    input_schema: dict[str, Any]


class WorkspaceTools:
    """Reads, writes and runs things, all inside one workspace."""

    def __init__(self, workspace: Workspace, commands: CommandRunner) -> None:
        """Hold the tree the tools work in and the runner they execute through.

        Args:
            workspace: The contained directory every path is resolved against.
            commands: How a command is run, bounded and cleaned.

        """
        self._workspace = workspace
        self._commands = commands

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Return every tool this agent publishes, in a stable order."""
        return (
            ToolDefinition(
                name="list_files",
                description=(
                    "List every file in the workspace with its size in bytes. "
                    "Takes no arguments."
                ),
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name="read_file",
                description=(
                    "Read one file of the workspace as text. Large files are truncated."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        }
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="search_files",
                description=(
                    "Search workspace text files for a literal string and return "
                    "matching path, line number, and line. Use path_pattern to "
                    "limit files, for example '*.py' or 'src/*'."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Literal text to find."},
                        "path_pattern": {
                            "type": "string",
                            "description": "Optional shell-style pattern for relative paths.",
                        },
                        "case_sensitive": {
                            "type": "boolean",
                            "description": "Defaults to true.",
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 200,
                            "description": "Maximum matches to return; defaults to 100.",
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name="write_file",
                description=(
                    "Write one file of the workspace, replacing it if it "
                    "exists and creating the directories it needs. The content "
                    "is the whole new file, not a patch."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The complete new content of the file.",
                        },
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolDefinition(
                name="edit_file",
                description=(
                    "Replace an exact text excerpt in an existing UTF-8 file atomically. "
                    "By default the excerpt must occur exactly once, so stale or ambiguous "
                    "edits fail safely. Prefer this over rewriting a whole existing file."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Workspace-relative path."},
                        "old_text": {"type": "string", "description": "Exact non-empty text to replace."},
                        "new_text": {"type": "string", "description": "Replacement text; may be empty."},
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence instead of requiring uniqueness.",
                        },
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            ),
            ToolDefinition(
                name="delete_path",
                description="Remove one file or directory from the workspace.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root.",
                        }
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="run_command",
                description=(
                    "Run one command in the workspace and return its exit "
                    "code and output. There is no shell: give the program and "
                    'its arguments as a list, e.g. ["python", "-m", '
                    '"unittest", "discover"]. The container has no network '
                    "unless the deployment granted one."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "The program and its arguments.",
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "description": (
                                "How long the command may run before it is stopped."
                            ),
                        },
                    },
                    "required": ["command"],
                },
            ),
        )

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        """Perform one published tool call and return what it produced.

        Args:
            name: Name of the tool, as published.
            arguments: The arguments the caller supplied.

        Returns:
            What the tool produced, as the text a model reads.

        Raises:
            ToolFailureError: If the tool is unknown, an argument is missing
                or of the wrong shape, or the operation itself was refused.

        """
        handlers = {
            "list_files": self._list_files,
            "read_file": self._read_file,
            "search_files": self._search_files,
            "write_file": self._write_file,
            "edit_file": self._edit_file,
            "delete_path": self._delete_path,
            "run_command": self._run_command,
        }
        handler = handlers.get(name)
        if handler is None:
            published = ", ".join(sorted(handlers))
            raise ToolFailureError(
                f"There is no tool called {name!r}. Tools: {published}."
            )
        try:
            return handler(arguments)
        except WorkspaceError as refused:
            raise ToolFailureError(str(refused)) from refused

    def _list_files(self, arguments: Mapping[str, Any]) -> str:
        """Return the workspace's files, one per line, with their sizes."""
        del arguments
        entries = self._workspace.entries()
        if not entries:
            return "The workspace is empty."
        listing = "\n".join(
            f"{entry.relative_path} ({entry.byte_size} bytes)" for entry in entries
        )
        if len(listing) <= _MAX_LISTING_CHARACTERS:
            return listing
        return (
            f"{listing[:_MAX_LISTING_CHARACTERS]}\n"
            f"... [truncated at {_MAX_LISTING_CHARACTERS} characters]"
        )

    def _read_file(self, arguments: Mapping[str, Any]) -> str:
        """Return one file's text."""
        return self._workspace.read_text(_text_argument(arguments, "path"))

    def _search_files(self, arguments: Mapping[str, Any]) -> str:
        """Find literal text across bounded workspace files."""
        query = _text_argument(arguments, "query")
        pattern = arguments.get("path_pattern", "*")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ToolFailureError("'path_pattern' must be a non-blank string when supplied.")
        case_sensitive = _boolean_argument(arguments, "case_sensitive", default=True)
        max_results = _bounded_integer_argument(
            arguments, "max_results", default=100, maximum=_MAX_SEARCH_RESULTS
        )
        wanted = query if case_sensitive else query.casefold()
        matches: list[str] = []
        files_searched = 0
        for entry in self._workspace.iter_entries():
            if not fnmatchcase(entry.relative_path, pattern):
                continue
            files_searched += 1
            text = self._workspace.read_text(
                entry.relative_path, max_bytes=_MAX_SEARCH_FILE_BYTES
            )
            for line_number, line in enumerate(text.splitlines(), 1):
                candidate = line if case_sensitive else line.casefold()
                if wanted not in candidate:
                    continue
                displayed = line if len(line) <= 300 else f"{line[:300]}..."
                matches.append(f"{entry.relative_path}:{line_number}: {displayed}")
                if len(matches) == max_results:
                    return "\n".join(matches) + f"\n... [stopped at {max_results} matches]"
        if not matches:
            return f"No matches in {files_searched} matching files."
        return "\n".join(matches)

    def _write_file(self, arguments: Mapping[str, Any]) -> str:
        """Write one whole file and report what was written."""
        path = _text_argument(arguments, "path")
        written = self._workspace.write_text(
            path, _text_argument(arguments, "content", allow_empty=True)
        )
        return f"Wrote {written} bytes to {path}."

    def _edit_file(self, arguments: Mapping[str, Any]) -> str:
        """Apply one exact, fail-closed replacement to an existing file."""
        path = _text_argument(arguments, "path")
        written, replacements = self._workspace.replace_text(
            path,
            _text_argument(arguments, "old_text"),
            _text_argument(arguments, "new_text", allow_empty=True),
            replace_all=_boolean_argument(arguments, "replace_all", default=False),
        )
        noun = "replacement" if replacements == 1 else "replacements"
        return f"Edited {path}: {replacements} {noun}, {written} bytes written."

    def _delete_path(self, arguments: Mapping[str, Any]) -> str:
        """Remove one path and report that it is gone."""
        path = _text_argument(arguments, "path")
        self._workspace.delete(path)
        return f"Removed {path}."

    def _run_command(self, arguments: Mapping[str, Any]) -> str:
        """Run one command and report how it ended and what it printed.

        Raises:
            ToolFailureError: If the command is not a list of strings, or the
                timeout is not a whole number.

        """
        command = _command_argument(arguments)
        try:
            result = self._commands.run(
                command, timeout_seconds=_timeout_argument(arguments)
            )
        except (TypeError, ValueError) as unusable:
            raise ToolFailureError(str(unusable)) from unusable
        status = (
            "timed out"
            if result.timed_out
            else f"exit code {result.exit_code}"
            if result.exit_code is not None
            else "did not start"
        )
        return "\n".join(
            (
                f"$ {' '.join(result.command)}",
                f"[{status}]",
                f"--- stdout ---\n{result.stdout}",
                f"--- stderr ---\n{result.stderr}",
            )
        )


def _text_argument(
    arguments: Mapping[str, Any], name: str, *, allow_empty: bool = False
) -> str:
    """Return one string argument.

    Raises:
        ToolFailureError: If the argument is absent, not a string, or blank when a
            value is required.

    """
    value = arguments.get(name)
    if not isinstance(value, str):
        raise ToolFailureError(f"{name!r} is required and must be a string.")
    if not allow_empty and not value.strip():
        raise ToolFailureError(f"{name!r} must not be blank.")
    return value


def _boolean_argument(
    arguments: Mapping[str, Any], name: str, *, default: bool
) -> bool:
    """Return an optional strict boolean (integers are not booleans here)."""
    value = arguments.get(name, default)
    if not isinstance(value, bool):
        raise ToolFailureError(f"{name!r} must be true or false.")
    return value


def _bounded_integer_argument(
    arguments: Mapping[str, Any], name: str, *, default: int, maximum: int
) -> int:
    """Return an optional positive integer no greater than a fixed bound."""
    value = arguments.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolFailureError(f"{name!r} must be a whole number.")
    if value < 1 or value > maximum:
        raise ToolFailureError(f"{name!r} must be between 1 and {maximum}.")
    return value


def _command_argument(arguments: Mapping[str, Any]) -> Sequence[str]:
    """Return the argument vector a command call named.

    Raises:
        ToolFailureError: If it is not a non-empty list of strings.

    """
    value = arguments.get("command")
    if isinstance(value, str) or not isinstance(value, list):
        raise ToolFailureError(
            "'command' must be a list of strings, e.g. ['python', '--version']."
        )
    if not value:
        raise ToolFailureError("'command' needs at least the program to run.")
    if not all(isinstance(argument, str) for argument in value):
        raise ToolFailureError("Every element of 'command' must be a string.")
    return [str(argument) for argument in value]


def _timeout_argument(arguments: Mapping[str, Any]) -> int | None:
    """Return the bound a command call asked for, if it asked for one.

    Raises:
        ToolFailureError: If the bound is not a positive whole number.

    """
    value = arguments.get("timeout_seconds")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolFailureError("'timeout_seconds' must be a whole number of seconds.")
    if value <= 0:
        raise ToolFailureError("'timeout_seconds' must be greater than zero.")
    return int(value)
