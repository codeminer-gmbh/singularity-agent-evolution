"""The one way this agent asks a language model for anything.

It is the official OpenAI client and nothing else. That buys two things worth
more than a hand-rolled transport: the image talks to anything that speaks the
OpenAI API — OpenAI itself, a gateway, a local server — by setting
``OPENAI_BASE_URL``, and tool calls travel in the provider's own format instead
of a private convention the prompt has to teach.

The MCP tools are turned into that format here, by :func:`tool_schemas`, so the
capabilities the model is offered are literally the ones the tool server
published. The responses API is used because a current reasoning model can
combine its reasoning and function tools there. Provider state stays disabled;
the response turn, including sealed reasoning, is carried by the session.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from openai import APIStatusError, OpenAI, omit
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseFunctionToolCall,
    ResponseIncludable,
    ResponseInputItemParam,
)

from evolving_agent.mcp_client import ToolDescription
from evolving_agent.settings import ModelAccess

_LOG = logging.getLogger(__name__)

_REQUEST_REFUSED = 400
RETRIES = 1
"""How many times the client itself retries a busy or broken service."""

ATTEMPTS_PER_EXCHANGE = 1 + RETRIES
"""The most times one exchange reaches the service."""

_NO_CREDENTIAL = "none-was-configured"
_EMPTY_SCHEMA: Mapping[str, Any] = {"type": "object", "properties": {}}
_CARRIED_REASONING: ResponseIncludable = "reasoning.encrypted_content"


class ModelUnavailableError(Exception):
    """The model could not be reached, refused the request, or answered unusably."""


@dataclass(frozen=True)
class ToolCall:
    """One tool request, retaining its raw JSON arguments for session recovery."""

    identifier: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    """One answer and the complete provider turn that must be carried forward."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    output: tuple[Mapping[str, Any], ...] = ()


def tool_schemas(published: Sequence[ToolDescription]) -> list[FunctionToolParam]:
    """Translate the MCP capabilities into Responses function definitions."""
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": dict(tool.input_schema) or dict(_EMPTY_SCHEMA),
            "strict": False,
        }
        for tool in published
    ]


class ModelClient:
    """Asks one configured model for one answer at a time."""

    def __init__(self, access: ModelAccess) -> None:
        self._access = access
        # Do not write credentials to the workspace.  Some local endpoints
        # accept an arbitrary key, while hosted ones will return a useful refusal.
        key = access.credential or _NO_CREDENTIAL
        try:
            self._client = OpenAI(
                api_key=key,
                base_url=access.base_url,
                timeout=float(access.timeout_seconds),
                max_retries=RETRIES,
            )
        except Exception as unavailable:
            # The official SDK normally uses OpenAIError, TypeError, or
            # ValueError here.  An OpenAI-compatible adapter can also fail in
            # arbitrary application code while it is constructed.  This is a
            # dependency boundary, not useful work for the agent to retry, so
            # normalize every ordinary failure.  BaseException deliberately
            # remains outside this path so shutdown and interruption work.
            raise ModelUnavailableError(
                f"The model client for {self.endpoint} could not be configured: "
                f"{unavailable}"
            ) from unavailable

    @property
    def endpoint(self) -> str:
        """Return where this client is asking, for a report to name."""
        return self._access.base_url or "the OpenAI API"

    def reply(
        self,
        *,
        conversation: Sequence[Mapping[str, Any]],
        tools: Sequence[FunctionToolParam] = (),
    ) -> ModelReply:
        """Ask the model once and validate the answer before the session uses it."""
        try:
            answered = self._client.responses.create(
                model=self._access.model_name,
                input=cast("list[ResponseInputItemParam]", list(conversation)),
                tools=list(tools) or omit,
                store=False,
                include=[_CARRIED_REASONING],
            )
        except Exception as unavailable:
            # Gateways and SDK hooks are third-party code.  Besides documented
            # API and validation errors, one can raise an arbitrary ordinary
            # exception before it returns a response.  Preserve the session's
            # recovery contract instead of bypassing probe reporting or
            # improvement rollback.  Do not catch BaseException.
            raise ModelUnavailableError(self._failure(unavailable)) from unavailable
        try:
            if not answered.output:
                raise ModelUnavailableError(
                    f"The model at {self.endpoint} answered with nothing."
                )
            _LOG.debug("The model produced %s output item(s).", len(answered.output))
            return _reply_of(answered)
        except ModelUnavailableError:
            raise
        except Exception as malformed:
            # ``model_dump`` and properties on permissively deserialized
            # gateway response objects can execute adapter code too.  Treat
            # every ordinary failure while inspecting them as an unusable
            # response before any requested tool can have side effects.
            raise ModelUnavailableError(
                f"The model at {self.endpoint} returned an unusable response: "
                f"{malformed}"
            ) from malformed

    def _failure(self, refused: Exception) -> str:
        if isinstance(refused, APIStatusError) and refused.status_code == _REQUEST_REFUSED:
            return (
                f"The model {self._access.model_name} at {self.endpoint} would not "
                f"serve this request: {refused}"
            )
        return f"The model at {self.endpoint} did not answer: {refused}"


def _reply_of(answered: Response) -> ModelReply:
    """Convert and validate a Responses reply before it reaches session logic.

    Compatible gateways sometimes deserialize successful responses loosely. In
    particular, an object or null in a function-call field must not become an
    uncaught error while the session is logging or sending a tool result. Raw
    *string* arguments remain deliberately unchecked here: the session can
    report invalid JSON to the model and let it correct the call.
    """
    text = answered.output_text.strip()
    calls: list[ToolCall] = []
    call_ids: set[str] = set()
    carried: list[Mapping[str, Any]] = []
    for position, item in enumerate(answered.output, start=1):
        dumped = item.model_dump(exclude_none=True)
        if not isinstance(dumped, Mapping):
            raise ValueError(f"output item {position} is not an object")
        # The complete output is sent back on the next Responses request.  A
        # permissive OpenAI-compatible gateway can put Python-only values in a
        # loosely decoded response; accepting one here would run its requested
        # tools and only then fail while serializing the next turn.  Reject it
        # at this boundary, before a malformed provider turn can cause side
        # effects in the workspace.
        try:
            json.dumps(dumped, allow_nan=False)
        except (TypeError, ValueError) as invalid_output:
            raise ValueError(
                f"output item {position} is not JSON-safe: {invalid_output}"
            ) from invalid_output
        carried.append(dumped)
        if not isinstance(item, ResponseFunctionToolCall):
            continue
        identifier = item.call_id
        name = item.name
        arguments = item.arguments
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"function call {position} has no usable call ID")
        if identifier in call_ids:
            # A function-call output is matched only by ``call_id``.  Sending
            # two outputs for one identifier makes the next provider request
            # ambiguous, even when the function names differ.
            raise ValueError(f"function call {position} repeats call ID {identifier!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"function call {position} has no usable name")
        if not isinstance(arguments, str):
            raise ValueError(f"function call {position} has non-string arguments")
        call_ids.add(identifier)
        calls.append(ToolCall(identifier=identifier, name=name, arguments=arguments))
    return ModelReply(text=text, tool_calls=tuple(calls), output=tuple(carried))
