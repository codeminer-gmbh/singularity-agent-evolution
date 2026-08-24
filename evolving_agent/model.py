"""The one way this agent asks a language model for anything.

The official OpenAI client provides the Responses API transport.  MCP tool
schemas are translated to that API's function definitions here, so the model is
only offered capabilities that the local tool server actually publishes.
Responses are sent with ``store: false``; the session carries the returned turn
(including encrypted reasoning) into the next request itself.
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
RETRIES = 1
"""How many times the SDK retries a transient failure per exchange."""

ATTEMPTS_PER_EXCHANGE = 1 + RETRIES
"""Maximum service attempts per exchange; timing tests derive budgets from it."""

_NO_CREDENTIAL = "none-was-configured"
_EMPTY_SCHEMA: Mapping[str, Any] = {"type": "object", "properties": {}}
_CARRIED_REASONING: ResponseIncludable = "reasoning.encrypted_content"


class ModelUnavailableError(Exception):
    """The model could not be configured, reached, or answered usefully."""


@dataclass(frozen=True)
class ToolCall:
    """One tool request exactly as the model supplied it."""

    identifier: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    """The textual, tool-call, and raw-item portions of one response turn."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    output: tuple[Mapping[str, Any], ...] = ()


def tool_schemas(published: Sequence[ToolDescription]) -> list[FunctionToolParam]:
    """Translate MCP's published tool descriptions to Responses tool schemas."""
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
        """Build the SDK client, reporting malformed endpoint configuration cleanly.

        Client construction itself can reject an invalid URL before the first
        request.  Treat that like any other unavailable model rather than
        leaking a traceback (and, in probe mode, potentially no result at all).
        """
        key = access.credential or _NO_CREDENTIAL
        self._access = access
        try:
            self._client = OpenAI(
                api_key=key,
                base_url=access.base_url,
                timeout=float(access.timeout_seconds),
                max_retries=RETRIES,
            )
        except (OpenAIError, ValueError) as invalid:
            raise ModelUnavailableError(
                f"The model client could not be configured: {invalid}"
            ) from invalid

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
        """Ask the model once and normalize its response for the session."""
        try:
            response = self._client.responses.create(
                model=self._access.model_name,
                input=cast(Sequence[ResponseInputItemParam], list(conversation)),
                tools=list(tools),
                store=False,
                include=[_CARRIED_REASONING],
            )
        except APIStatusError as refused:
            if refused.status_code == _REQUEST_REFUSED:
                raise ModelUnavailableError(
                    f"The model at {self.endpoint} refused this request (HTTP 400)."
                ) from refused
            raise ModelUnavailableError(
                f"The model at {self.endpoint} returned HTTP {refused.status_code}."
            ) from refused
        except OpenAIError as unavailable:
            raise ModelUnavailableError(
                f"The model at {self.endpoint} could not be reached: {unavailable}"
            ) from unavailable
        return _reply_of(response)


def _reply_of(response: Response) -> ModelReply:
    """Extract actionable pieces while retaining every provider output item."""
    output = tuple(_item_as_mapping(item) for item in response.output)
    calls = tuple(
        ToolCall(
            identifier=item.call_id,
            name=item.name,
            arguments=item.arguments,
        )
        for item in response.output
        if isinstance(item, ResponseFunctionToolCall)
    )
    return ModelReply(text=response.output_text.strip(), tool_calls=calls, output=output)


def _item_as_mapping(item: Any) -> Mapping[str, Any]:
    """Serialize an SDK output item in the exact input-item shape it supports."""
    if hasattr(item, "model_dump"):
        return cast(Mapping[str, Any], item.model_dump(exclude_none=True))
    # This fallback is chiefly for compatible SDK objects used by endpoints and
    # tests; a plain mapping is already suitable Responses input.
    if isinstance(item, Mapping):
        return dict(item)
    raise ModelUnavailableError("The model returned an output item that cannot be reused.")
