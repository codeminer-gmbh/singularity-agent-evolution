"""A bounded model/tool conversation."""
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from evolving_agent.mcp_client import ToolDescription, ToolOutcome
from evolving_agent.model import ModelReply, ToolCall, tool_schemas

_LOG = logging.getLogger(__name__)
_HISTORY_LIMIT = 24
_OBSERVATION_LIMIT = 8000
_LOGGED_ARGUMENT_CHARACTERS = 400
_MAX_ARGUMENT_CHARACTERS = 100_000
_TOOL_RESULT = "function_call_output"
_EMPTY_REPLY_NUDGE = "Please either answer the request or call a tool."

class Replies(Protocol):
    def reply(self, *, conversation: Sequence[Mapping[str, Any]], tools: Sequence[Any] = ()) -> ModelReply: ...
class Tools(Protocol):
    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome: ...

@dataclass(frozen=True)
class SessionOutcome:
    """How one session ended and the bounded context usable for a final answer."""
    finished: bool
    summary: str
    steps: int
    reason: str
    conversation: tuple[Mapping[str, Any], ...] = ()

class Deadline:
    """The moment after which a run stops asking for another step."""
    def __init__(self, seconds: float) -> None:
        self._ends = time.monotonic() + max(0.0, seconds)
    def expired(self) -> bool:
        return time.monotonic() >= self._ends
    def remaining(self) -> float:
        return max(0.0, self._ends - time.monotonic())

class ToolAgentSession:
    """Run a model with the published MCP tools and a bounded turn budget."""
    def __init__(self, model: Replies, tools: Tools, published: Sequence[ToolDescription], *, deadline: Deadline, max_steps: int) -> None:
        self._model, self._tools = model, tools
        self._schemas = tool_schemas(published)
        self._deadline, self._max_steps = deadline, max(1, max_steps)

    def run(self, *, instructions: str, opening: str, max_steps: int | None = None) -> SessionOutcome:
        conversation: list[Mapping[str, Any]] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": opening},
        ]
        limit = self._max_steps if max_steps is None else max(0, max_steps)
        steps = 0
        while steps < limit:
            if self._deadline.expired():
                return self._outcome(False, "", steps, "time budget exhausted", conversation)
            reply = self._model.reply(conversation=conversation, tools=self._schemas)
            # Responses output is the provider's complete turn, including
            # encrypted reasoning that must be carried into later requests.
            conversation.extend(reply.output)
            if not reply.tool_calls:
                if reply.text.strip():
                    return self._outcome(True, reply.text, steps, "answered", conversation)
                conversation.append({"role": "user", "content": _EMPTY_REPLY_NUDGE})
                steps += 1
                continue
            for call in reply.tool_calls:
                conversation.append(self._observe(call))
            steps += 1
        return self._outcome(False, "", steps, "tool-step budget exhausted", conversation)

    def _observe(self, call: ToolCall) -> Mapping[str, Any]:
        """Return a protocol-valid observation for even broken tool adapters.

        A third-party adapter can raise arbitrary ordinary exceptions, or
        return an object lacking the documented fields.  Both are evidence the
        model can react to, not a reason to bypass probe reporting or the
        improvement rollback path.  BaseException deliberately remains live
        for interrupts and process shutdown.
        """
        if self._deadline.expired():
            return self._tool_output(call.identifier, "The run deadline expired; this tool was not called.")
        try:
            arguments = _arguments(call.arguments)
        except (TypeError, ValueError, json.JSONDecodeError) as invalid:
            return self._tool_output(call.identifier, f"Tool arguments were invalid: {invalid}")
        _LOG.debug("Calling tool %s with %s", call.name, _short(call.arguments, _LOGGED_ARGUMENT_CHARACTERS))
        try:
            outcome = self._tools.call(call.name, arguments)
            text = outcome.text if isinstance(outcome.text, str) else "Tool returned non-text output."
            output = ("Tool error: " if outcome.is_error else "") + _short(text, _OBSERVATION_LIMIT)
        except Exception as failure:
            _LOG.warning("Tool %s failed: %s", call.name, failure)
            output = f"Tool call failed: {failure}"
        return self._tool_output(call.identifier, output)

    @staticmethod
    def _tool_output(identifier: str, output: str) -> Mapping[str, Any]:
        return {"type": _TOOL_RESULT, "call_id": identifier, "output": output}
    @staticmethod
    def _outcome(finished: bool, summary: str, steps: int, reason: str, conversation: list[Mapping[str, Any]]) -> SessionOutcome:
        return SessionOutcome(finished, summary, steps, reason, tuple(_recent(conversation)))

def _arguments(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str): raise TypeError("tool arguments are not text")
    if len(raw) > _MAX_ARGUMENT_CHARACTERS: raise ValueError("tool arguments are too large")
    decoded = json.loads(raw)
    if not isinstance(decoded, Mapping): raise ValueError("tool arguments must be a JSON object")
    return dict(decoded)

def _recent(conversation: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if len(conversation) <= _HISTORY_LIMIT: return list(conversation)
    return [conversation[0], *conversation[-(_HISTORY_LIMIT - 1):]]
def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n[output truncated]"
