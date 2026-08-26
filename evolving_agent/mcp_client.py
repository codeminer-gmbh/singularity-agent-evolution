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

import base64
import binascii
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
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
class ToolImage:
    """A validated image content block from MCP."""

    data: bytes
    mime_type: str


@dataclass(frozen=True)
class ToolOutcome:
    """What one tool call produced, and whether the tool refused the work."""

    text: str
    is_error: bool
    images: tuple[ToolImage, ...] = ()


class McpClient:
    """One connected tool server, for the length of one agent run."""

    def __init__(self, server: WorkspaceMcpServer) -> None:
        """Hold the server every message is handed to.

        Args:
            server: The published capabilities this client reaches.

        """
        self._server = server
        self._next_id = 0
        # Read-only provider batches may issue MCP requests concurrently.
        # Protect allocation, not the server round trip: responses carry their
        # captured ID and are valid even when they return out of order.
        self._id_lock = Lock()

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
            name: Name of the tool to call.
            arguments: The arguments to call it with.

        Raises:
            McpError: If the server refuses the call itself, as opposed to the
                tool refusing the work.

        """
        result = self._request(
            "tools/call", {"name": name, "arguments": dict(arguments)}
        )
        # This is a protocol boundary even though the normal server is local.
        # Do not turn malformed fields into a plausible (and possibly inverted)
        # observation: in particular, bool("false") is True in Python.
        parts = result.get("content")
        if not isinstance(parts, list):
            raise McpError("The tool server returned no content list for a tool call.")
        error_flag = result.get("isError", False)
        if not isinstance(error_flag, bool):
            raise McpError("The tool server gave a non-boolean tool error flag.")
        text_parts: list[str] = []
        images: list[ToolImage] = []
        for position, part in enumerate(parts, start=1):
            if not isinstance(part, Mapping):
                raise McpError(f"Tool content item {position} is not an object.")
            # MCP permits non-text content blocks. They have no faithful text
            # representation here, so leave them out; malformed *text* blocks,
            # however, must not be silently coerced with str().
            kind = part.get("type")
            if not isinstance(kind, str):
                raise McpError(f"Tool content item {position} has no usable type.")
            if kind == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise McpError(f"Tool text content item {position} has no text.")
                text_parts.append(text)
            elif kind == "image":
                encoded = part.get("data")
                mime = part.get("mimeType")
                if not isinstance(encoded, str) or not isinstance(mime, str):
                    raise McpError(f"Tool image content item {position} is malformed.")
                if mime not in {"image/png", "image/jpeg", "image/gif", "image/webp"}:
                    raise McpError(f"Tool image content item {position} has an unsupported MIME type.")
                try:
                    data = base64.b64decode(encoded, validate=True)
                except (ValueError, binascii.Error) as invalid:
                    raise McpError(f"Tool image content item {position} is not valid base64.") from invalid
                if not data or len(data) > 10_000_000:
                    raise McpError(f"Tool image content item {position} has an invalid size.")
                images.append(ToolImage(data, mime))
        if error_flag and images:
            raise McpError("A failed tool result cannot attach image content.")
        return ToolOutcome(text="\n".join(text_parts), is_error=error_flag, images=tuple(images))

    def _request(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        """Send one request and return the result it was answered with.

        Raises:
            McpError: If the server answers with an error, or with something
                that is not a result.

        """
        with self._id_lock:
            self._next_id += 1
            request_id = self._next_id
        answer = self._server.handle(
            {
                "jsonrpc": _JSONRPC_VERSION,
                "id": request_id,
                "method": method,
                "params": dict(params),
            }
        )
        if not isinstance(answer, Mapping):
            raise McpError(f"The tool server's answer to {method!r} is not an object.")
        if answer.get("jsonrpc") != _JSONRPC_VERSION:
            raise McpError(f"The tool server's answer to {method!r} has no JSON-RPC version.")
        response_id = answer.get("id")
        # bool is an int subclass, so equality alone would accept ``true`` as
        # the response to request 1 even though it is not that JSON-RPC ID.
        if type(response_id) is not int or response_id != request_id:
            raise McpError(f"The tool server's answer to {method!r} has the wrong request ID.")
        has_failure = "error" in answer
        has_result = "result" in answer
        if has_failure:
            failure = answer["error"]
            if not isinstance(failure, Mapping):
                raise McpError(f"The tool server's error for {method!r} is not an object.")
            if has_result:
                raise McpError(f"The tool server's answer to {method!r} has both result and error.")
            message = failure.get("message")
            raise McpError(
                f"The tool server refused {method!r}: "
                f"{message if isinstance(message, str) else 'an invalid error'}"
            )
        if not has_result or not isinstance(answer["result"], Mapping):
            raise McpError(f"The tool server's answer to {method!r} is not a result.")
        return answer["result"]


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
