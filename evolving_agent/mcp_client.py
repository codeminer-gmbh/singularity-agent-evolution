"""The client half of the tool boundary: MCP, in this process.

The client speaks the same JSON-RPC the stdio server answers, and hands each
message straight to the server object instead of writing it down a pipe. A pipe
would buy process isolation the agent does not want here — both halves are the
same program under the same limits — and would cost every run a child process
and a handshake. Attaching a *different* client over stdio still works and is
what ``python -m evolving_agent.mcp_server`` is for.

A tool that *refused* is not an error here: it comes back as an outcome marked
in error, carrying the sentence the server wrote, which is exactly what the
model needs in order to try something else.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evolving_agent.commands import Budget
from evolving_agent.mcp_server import WorkspaceMcpServer, build_server

_JSONRPC_VERSION = "2.0"
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
"""Names accepted by both MCP and OpenAI function-tool definitions."""


class McpError(Exception):
    """The tool server answered with something that is not a result."""


@dataclass(frozen=True)
class ToolDescription:
    """One tool as the server published it."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True)
class ToolOutcome:
    """What one tool call produced, and whether the tool refused the work."""

    text: str
    is_error: bool


class McpClient:
    """One connected tool server, for the length of one agent run."""

    def __init__(self, server: WorkspaceMcpServer) -> None:
        """Hold the server every message is handed to.

        Args:
            server: The published capabilities this client reaches.

        """
        self._server = server
        self._next_id = 0

    def list_tools(self) -> tuple[ToolDescription, ...]:
        """Return every tool the server publishes.

        A malformed description is a broken tool boundary, not an absent tool:
        silently dropping it or coercing its fields would make the advertised
        and callable surfaces diverge.  In particular, validating the schema
        here prevents an arbitrary response value from reaching the model
        adapter, where it would otherwise cause an unrelated ``TypeError``.

        Returns:
            The published tools, in the order the server listed them.

        Raises:
            McpError: If the server answers with something that is not a valid
                tool list.

        """
        published = self._request("tools/list", {}).get("tools")
        if not isinstance(published, list):
            raise McpError("The tool server published no tool list.")
        descriptions: list[ToolDescription] = []
        names: set[str] = set()
        for position, tool in enumerate(published, start=1):
            if not isinstance(tool, Mapping):
                raise McpError(f"Tool {position} in the published list is not an object.")
            name = tool.get("name")
            description = tool.get("description")
            schema = tool.get("inputSchema")
            if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
                raise McpError(
                    f"Tool {position} has an unusable name; names must contain only "
                    "letters, digits, underscores, or hyphens and be at most 64 characters."
                )
            if name in names:
                raise McpError(f"The tool server published {name!r} more than once.")
            if not isinstance(description, str):
                raise McpError(f"Tool {name!r} has no text description.")
            if not isinstance(schema, Mapping):
                raise McpError(f"Tool {name!r} has no object input schema.")
            try:
                # The Responses API serializes these definitions later. Check
                # now so a malformed/custom server is reported at the tool
                # boundary rather than failing a model exchange without a
                # recovery path.
                json.dumps(schema, allow_nan=False)
            except (TypeError, ValueError) as invalid_schema:
                raise McpError(
                    f"Tool {name!r} has an input schema that is not JSON-serializable: "
                    f"{invalid_schema}"
                ) from invalid_schema
            names.add(name)
            # Keep an independent top-level mapping rather than retaining the
            # server response object.
            descriptions.append(
                ToolDescription(
                    name=name,
                    description=description,
                    input_schema=dict(schema),
                )
            )
        return tuple(descriptions)

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        """Call one tool and return what it produced.

        Args:
            name: Name of the tool to call.
            arguments: The arguments to call it with.

        Returns:
            The tool's text output, and whether the tool refused the work.

        Raises:
            McpError: If the server refuses the call itself, as opposed to the
                tool refusing the work.

        """
        result = self._request(
            "tools/call", {"name": name, "arguments": dict(arguments)}
        )
        parts = result.get("content")
        text = (
            "\n".join(
                str(part.get("text", ""))
                for part in parts
                if isinstance(part, dict) and part.get("type") == "text"
            )
            if isinstance(parts, list)
            else ""
        )
        return ToolOutcome(text=text, is_error=bool(result.get("isError")))

    def _request(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        """Send one request and return the result it was answered with.

        Raises:
            McpError: If the server answers with an error, or with something
                that is not a result.

        """
        self._next_id += 1
        answer = self._server.handle(
            {
                "jsonrpc": _JSONRPC_VERSION,
                "id": self._next_id,
                "method": method,
                "params": dict(params),
            }
        )
        if not isinstance(answer, Mapping):
            raise McpError(f"The tool server's answer to {method!r} is not an object.")
        failure = answer.get("error")
        if isinstance(failure, Mapping):
            raise McpError(
                f"The tool server refused {method!r}: {failure.get('message')}"
            )
        result = answer.get("result")
        if not isinstance(result, Mapping):
            raise McpError(f"The tool server's answer to {method!r} is not a result.")
        return result


def connect(root: Path, budget: Budget | None = None) -> McpClient:
    """Return a client connected to a tool server rooted at one directory.

    Args:
        root: The workspace the tools may read, write and run things in.
        budget: What is left of the run being served, when there is one, so
            that no command these tools start outlives it.

    Returns:
        The connected client.

    Raises:
        WorkspaceError: If the workspace itself cannot be used.

    """
    return McpClient(build_server(root, budget))
