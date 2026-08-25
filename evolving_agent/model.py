"""The one way this agent asks a language model for anything.

It is the official OpenAI client and nothing else. That buys two things worth
more than a hand-rolled transport: the image talks to anything that speaks the
OpenAI API — OpenAI itself, a gateway, a local server — by setting
``OPENAI_BASE_URL``, and tool calls travel in the provider's own format instead
of a private convention the prompt has to teach.

The MCP tools are turned into that format here, by :func:`tool_schemas`, so the
capabilities the model is offered are literally the ones the tool server
published. Nothing is written out by hand, so nothing can drift.

The responses API, because that is the endpoint a current reasoning model does
tool calling on. The GPT-5 family this image asks for by default refuses
function tools and its own reasoning together in a chat completion, and names
the two ways out: ``/v1/responses``, or a model that does not reason. Every step
of every session is a tool call, so giving up the reasoning would be giving up
the model — the endpoint is the thing that moves instead. What that costs is
stated where it is paid: ``OPENAI_BASE_URL`` has to name something that serves
``/v1/responses``, and the README says so.

The provider is still asked to keep nothing. ``store`` is false, and what the
model produces — the reasoning between one tool call and the next included,
encrypted, because that is the only form a stateless caller gets it in — comes
back to be carried forward by the session. So the conversation remains this
agent's own, which is what lets a long run trim its own history, and every
request carries the whole of what it needs to be answered.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from openai import APIStatusError, OpenAI, OpenAIError, omit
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
"""The status an endpoint answers with when the request itself is the problem.

A model that is reachable can still refuse what it was sent — a name it does not
know, an endpoint it does not serve. That is this image's own configuration
being wrong rather than the service being down, and is reported in those words
instead of as a model that did not answer.
"""

RETRIES = 1
"""How many times the client itself retries a busy or broken service."""

ATTEMPTS_PER_EXCHANGE = 1 + RETRIES
"""The most times one exchange reaches the service: the first try and retries."""

_NO_CREDENTIAL = "none-was-configured"
"""What is sent when the environment carried no credential."""

_EMPTY_SCHEMA: Mapping[str, Any] = {"type": "object", "properties": {}}

_CARRIED_REASONING: ResponseIncludable = "reasoning.encrypted_content"
"""What a stateless caller asks for so the model gets its own reasoning back."""


class ModelUnavailableError(Exception):
    """The model could not be reached, refused the request, or answered unusably."""


@dataclass(frozen=True)
class ToolCall:
    """One tool the model asked for, exactly as it asked for it."""

    identifier: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    """One answer, its requested calls, and the API turn to carry forward."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    output: tuple[Mapping[str, Any], ...] = ()


def tool_schemas(published: Sequence[ToolDescription]) -> list[FunctionToolParam]:
    """Return the MCP tools as the function definitions the API takes."""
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
        key = access.credential or _NO_CREDENTIAL
        self._access = access
        try:
            self._client = OpenAI(
                api_key=key,
                base_url=access.base_url,
                timeout=float(access.timeout_seconds),
                max_retries=RETRIES,
            )
        except (OpenAIError, ValueError) as unavailable:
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
        """Ask the model once and return what it answered with."""
        try:
            answered = self._client.responses.create(
                model=self._access.model_name,
                input=cast("list[ResponseInputItemParam]", list(conversation)),
                tools=list(tools) or omit,
                store=False,
                include=[_CARRIED_REASONING],
            )
        except OpenAIError as unreachable:
            raise ModelUnavailableError(self._failure(unreachable)) from unreachable
        try:
            if not answered.output:
                raise ModelUnavailableError(
                    f"The model at {self.endpoint} answered with nothing."
                )
            _LOG.debug("The model produced %s output item(s).", len(answered.output))
            return _reply_of(answered)
        except (AttributeError, TypeError, ValueError) as malformed:
            raise ModelUnavailableError(
                f"The model at {self.endpoint} returned an unusable response: "
                f"{malformed}"
            ) from malformed

    def _failure(self, refused: OpenAIError) -> str:
        """Return a useful description of an exchange that could not complete."""
        if isinstance(refused, APIStatusError) and refused.status_code == _REQUEST_REFUSED:
            return (
                f"The model {self._access.model_name} at {self.endpoint} would not "
                f"serve this request: {refused}"
            )
        return f"The model at {self.endpoint} did not answer: {refused}"


def _reply_of(answered: Response) -> ModelReply:
    """Return one response as a reply, rejecting calls that cannot be answered.

    A call ID is the join key between a function call and its function result.
    Passing a blank, non-string, or duplicate one on to the next Responses
    request creates an invalid history that the model cannot repair. Validate
    this provider boundary before starting tools, so a malformed compatible
    gateway is reported as an unusable response rather than poisoning a later
    exchange.
    """
    return ModelReply(
        text=answered.output_text.strip(),
        tool_calls=_tool_calls_of(answered.output),
        output=tuple(item.model_dump(exclude_none=True) for item in answered.output),
    )


def _tool_calls_of(output: Sequence[Any]) -> tuple[ToolCall, ...]:
    """Extract protocol-complete function calls from one model output turn."""
    calls: list[ToolCall] = []
    identifiers: set[str] = set()
    for item in output:
        if not isinstance(item, ResponseFunctionToolCall):
            continue
        identifier = item.call_id
        name = item.name
        arguments = item.arguments
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("a function call has no usable call_id")
        if identifier in identifiers:
            raise ValueError(f"the response repeats function call id {identifier!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"function call {identifier!r} has no usable name")
        if arguments is None:
            arguments = "{}"
        if not isinstance(arguments, str):
            raise ValueError(f"function call {identifier!r} has non-text arguments")
        identifiers.add(identifier)
        calls.append(ToolCall(identifier=identifier, name=name, arguments=arguments))
    return tuple(calls)
