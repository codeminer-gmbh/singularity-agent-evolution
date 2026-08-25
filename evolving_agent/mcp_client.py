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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evolving_agent.commands import Budget
from evolving_agent.mcp_server import WorkspaceMcpServer, build_server

_JSONRPC_VERSION = "2.0"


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
        Duplicate names are rejected for the same reason: the model API cannot
        distinguish two functions with one name.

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
            if not isinstance(name, str) or not name.strip():
                raise McpError(f"Tool {position} has no usable name.")
            if name in names:
                raise McpError(f"Tool {name!r} was published more than once.")
            if not isinstance(description, str):
                raise McpError(f"Tool {name!r} has no text description.")
            if not isinstance(schema, Mapping):
                raise McpError(f"Tool {name!r} has no object input schema.")
            copied_schema = dict(schema)
            try:
                # Function definitions cross a JSON API boundary.  Catch a
                # non-JSON value now, close to the faulty MCP publication,
                # instead of allowing model-client serialization to abort the
                # run with an opaque error.  NaN and infinity are excluded
                # because they are Python extensions, not JSON values.
                json.dumps(copied_schema, allow_nan=False)
            except (TypeError, ValueError) as invalid_schema:
                raise McpError(
                    f"Tool {name!r} has an input schema that is not JSON: "
                    f"{invalid_schema}"
                ) from invalid_schema
            names.add(name)
            # Keep an independent top-level mapping rather than retaining the
            # server response object.
            descriptions.append(
                ToolDescription(
                    name=name,
                    description=description,
                    input_schema=copied_schema,
                )
            )
        return tuple(descriptions)

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        """Call one tool and return what it produced, and whether it refused.

        Args:
            name: Name of the tool, as published.
            arguments: The arguments to call it with.

        Raises:
            McpError: If the server refuses the call itself, or its successful
                response is not a valid MCP tool result.

        """
        result = self._request(
            "tools/call", {"name": name, "arguments": dict(arguments)}
        )
        return _tool_outcome(result)

    def _request(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        """Send one request and return the result it was answered with.

        The identifier check matters even for the in-process server.  It keeps
        an alternate or faulty adapter from associating one tool call with a
        response to another: accepting that response would teach the model a
        false fact, which is harder to recover from than a visible boundary
        error.

        Raises:
            McpError: If the server answers with an error, a response to a
                different request, or something that is not a result.

        """
        self._next_id += 1
        identifier = self._next_id
        answer = self._server.handle(
            {
                "jsonrpc": _JSONRPC_VERSION,
                "id": identifier,
                "method": method,
                "params": dict(params),
            }
        )
        if not isinstance(answer, Mapping):
            raise McpError(f"The tool server's answer to {method!r} is not an object.")
        if answer.get("jsonrpc") != _JSONRPC_VERSION:
            raise McpError(f"The tool server's answer to {method!r} has no JSON-RPC version.")
        response_id = answer.get("id")
        # bool compares equal to an int in Python, but is never this client's
        # numeric request ID (and is not a JSON-RPC Number ID).
        if type(response_id) is not int or response_id != identifier:
            raise McpError(f"The tool server's answer to {method!r} has the wrong ID.")
        failure = answer.get("error")
        if isinstance(failure, Mapping):
            raise McpError(
                f"The tool server refused {method!r}: {failure.get('message')}"
            )
        result = answer.get("result")
        if not isinstance(result, Mapping):
            raise McpError(f"The tool server's answer to {method!r} is not a result.")
        return result


def _tool_outcome(result: Mapping[str, Any]) -> ToolOutcome:
    """Validate and turn an MCP ``tools/call`` result into an observation.

    Do not coerce malformed content with ``str`` or truthiness.  A malformed
    ``isError`` value or text item otherwise looks like a successful empty
    tool call, hiding a broken boundary from the model and from mode recovery.
    Non-text MCP content is valid but has no textual observation for this
    text-only agent, so it is retained as an empty result rather than rejected.
    """
    parts = result.get("content")
    if not isinstance(parts, list):
        raise McpError("The tool server's result has no content list.")
    error = result.get("isError", False)
    if not isinstance(error, bool):
        raise McpError("The tool server's result has a non-boolean isError flag.")
    text_parts: list[str] = []
    for position, part in enumerate(parts, start=1):
        if not isinstance(part, Mapping):
            raise McpError(f"Tool-result content item {position} is not an object.")
        content_type = part.get("type")
        if not isinstance(content_type, str):
            raise McpError(f"Tool-result content item {position} has no type.")
        if content_type == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise McpError(
                    f"Text tool-result content item {position} has no text."
                )
            text_parts.append(text)
    return ToolOutcome(text="\n".join(text_parts), is_error=error)


def connect(root: Path, budget: Budget | None = None) -> McpClient:
    """Return a client connected to a tool server rooted at one directory.

    Args:
        root: The workspace the tools may read, write and run things in.
        budget: What is left of the run being served, when they serve one,
            so that no command it starts outlives it.

    Returns:
        The connected client.

    Raises:
        WorkspaceError: If the workspace itself cannot be used.

    """
    return McpClient(build_server(root, budget))
