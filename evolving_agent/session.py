"""The loop: ask the model what to do, do it, tell it what happened.

One step is one exchange. The model is given the tools the MCP server published,
in the provider's own function-calling format, and answers either by asking for
tool calls or by saying something. A reply that asks for no tool and contains
text is the answer, because there is nothing left for the agent to do with it.
A blank no-tool response is instead made visible to the model and prompted once
more: it is not an answer a caller can use. So there is no reply format to
teach, nothing to parse out of prose, and no way for the model to name a tool
that does not exist.

The conversation is a list of the API's own input items rather than of messages,
and grows the way that API is answered: the turn the model produced goes back
verbatim — its tool calls, and the reasoning it did to arrive at them — followed
by one result item per call, matched to it by the identifier the model gave. The
provider stores none of it, so this list is the whole of the run's memory.

Three things end a session, and each is reported rather than raised: the model
gave its answer, the step limit was reached, or the time budget ran out. A run
that stops on a budget has still done everything it did up to that point, and
in improvement mode that work is in the workspace and is kept.
"""

import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from evolving_agent.mcp_client import McpError, ToolDescription, ToolOutcome
from evolving_agent.model import ModelReply, ToolCall, tool_schemas

_LOG = logging.getLogger(__name__)

_HISTORY_LIMIT = 32
"""How many recent items are carried forward, besides the opening two.

The system instruction and the message saying what the run is *for* are what a
session means, so they are never dropped; the middle of a long session is the
part a model needs least.
"""

_OBSERVATION_LIMIT = 8_000
_LOGGED_ARGUMENT_CHARACTERS = 200
_MAX_TOOL_CALLS_PER_TURN = 16
"""Maximum side-effecting calls accepted from one model response.

A model normally batches only a few independent reads.  A malformed or hostile
response, however, can contain arbitrarily many calls, each of which may start
a command or write a file.  Every requested call still gets a protocol-valid
result, but calls beyond this bound are refused so one exchange cannot consume
the entire run or grow its history without bound.
"""

_TOOL_RESULT = "function_call_output"
_EMPTY_REPLY_NUDGE = (
    "Your previous response contained neither an answer nor a tool call. "
    "Give the complete answer now, or use a tool if more work is necessary."
)
_TOO_MANY_CALLS = (
    "[error] this response requested too many tool calls; only the first "
    f"{_MAX_TOOL_CALLS_PER_TURN} were run. Ask for the remaining work in a later response."
)
_TIME_EXPIRED = (
    "[error] the run's time budget expired before this tool call was started; "
    "report what you already know instead."
)

_CONTINUES_A_TURN = frozenset({_TOOL_RESULT})
"""Items which cannot begin a retained history.

A function call begins the model's action part of a turn; its result follows it.
When a history cut lands between those two, only the output is necessarily
orphaned. Keeping calls (and their later outputs) is important for a batched
response, whose whole action portion can be larger than the nominal history
limit.
"""


class Replies(Protocol):
    """Whoever decides what this agent does next."""

    def reply(
        self,
        *,
        conversation: Sequence[Mapping[str, Any]],
        tools: Sequence[Any] = (),
    ) -> ModelReply:
        """Return the answer to one exchange."""
        ...


class Tools(Protocol):
    """Whatever the steps are actually taken through."""

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        """Perform one tool call and return what it produced.

        Raises:
            McpError: If the tool boundary itself failed, as opposed to the
                tool refusing the work.

        """
        ...


@dataclass(frozen=True)
class SessionOutcome:
    """How one session ended, what it says it achieved, and its usable context.

    ``conversation`` is the bounded, protocol-valid history available when a
    probe needs one final answer after its tool-step limit.  It is deliberately
    not a log: keeping paired function calls and outputs lets the model use the
    evidence it already gathered rather than restarting from the question.
    """

    finished: bool
    summary: str
    steps: int
    reason: str
    conversation: tuple[Mapping[str, Any], ...] = ()


class Deadline:
    """The moment after which a run stops asking for another step."""

    def __init__(self, seconds: float) -> None:
        """Start the clock.

        Args:
            seconds: How long from now the deadline is.

        """
        self._ends_at = time.monotonic() + seconds

    def expired(self) -> bool:
        """Report whether the deadline has passed."""
        return self.remaining() <= 0

    def remaining(self) -> float:
        """Return how many seconds are left, never below zero."""
        return max(0.0, self._ends_at - time.monotonic())


class ToolAgentSession:
    """Runs one model-driven session against one set of MCP tools."""

    def __init__(
        self,
        model: Replies,
        tools: Tools,
        published: Sequence[ToolDescription] = (),
        *,
        deadline: Deadline,
        max_steps: int,
    ) -> None:
        """Hold where one session gets its model, tools, and bounds."""
        self._model = model
        self._tools = tools
        self._schemas = tool_schemas(published)
        self._deadline = deadline
        self._max_steps = max_steps

    def run(
        self, *, instructions: str, opening: str, max_steps: int | None = None
    ) -> SessionOutcome:
        """Take steps until the model answers, or a bound is reached."""
        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": opening},
        ]
        steps = 0
        step_limit = self._max_steps if max_steps is None else min(
            self._max_steps, max(0, max_steps)
        )
        while steps < step_limit:
            if self._deadline.expired():
                return SessionOutcome(
                    finished=False,
                    summary="",
                    steps=steps,
                    reason="the time budget ran out",
                    conversation=tuple(_recent(conversation)),
                )
            steps += 1
            reply = self._model.reply(
                conversation=_recent(conversation), tools=self._schemas
            )
            if not reply.tool_calls:
                if reply.text:
                    _LOG.info("Step %s: done after %s steps", steps, steps)
                    return SessionOutcome(
                        finished=True,
                        summary=reply.text,
                        steps=steps,
                        reason="the agent reported that the work was done",
                        conversation=tuple(_recent(conversation)),
                    )
                _LOG.warning("Step %s: the model gave no answer or tool call", steps)
                conversation.extend(dict(item) for item in reply.output)
                conversation.append({"role": "user", "content": _EMPTY_REPLY_NUDGE})
                continue
            conversation.extend(dict(item) for item in reply.output)
            conversation.extend(
                {
                    "type": _TOOL_RESULT,
                    "call_id": call.identifier,
                    "output": self._observation_for(steps, position, call),
                }
                for position, call in enumerate(reply.tool_calls, start=1)
            )
        return SessionOutcome(
            finished=False,
            summary="",
            steps=steps,
            reason=f"the step limit of {step_limit} was reached",
            conversation=tuple(_recent(conversation)),
        )

    def _observation_for(self, step: int, position: int, call: ToolCall) -> str:
        """Return one call's result without letting a batch escape run bounds.

        The refusal remains a function-call output rather than dropping the
        call: Responses histories require every function call to be paired.
        """
        if position > _MAX_TOOL_CALLS_PER_TURN:
            return _TOO_MANY_CALLS
        if self._deadline.expired():
            return _TIME_EXPIRED
        return self._observe(step, call)

    def _observe(self, step: int, call: ToolCall) -> str:
        """Take one step and return what the model is told about it."""
        _LOG.info("Step %s: %s %s", step, call.name, _short(call.arguments))
        arguments = _arguments(call.arguments)
        if isinstance(arguments, str):
            return f"[error] {arguments}"
        try:
            outcome = self._tools.call(call.name, arguments)
            text = outcome.text[:_OBSERVATION_LIMIT] or "(no output)"
            return f"[error] {text}" if outcome.is_error else text
        except McpError as broken:
            _LOG.warning("Step %s: the tool boundary failed: %s", step, broken)
            return f"[error] {broken}"
        except Exception as unexpected:
            description = str(unexpected) or type(unexpected).__name__
            _LOG.exception("Step %s: tool %s failed unexpectedly", step, call.name)
            return (
                "[error] the tool call failed unexpectedly "
                f"({description[:_OBSERVATION_LIMIT]}); try another approach"
            )


def _arguments(raw: str) -> dict[str, Any] | str:
    """Return one call's arguments, or the sentence saying why they are unusable."""
    try:
        parsed = json.loads(raw or "{}")
    except ValueError as malformed:
        return f"the arguments are not valid JSON ({malformed}); send them again"
    if not isinstance(parsed, dict):
        return "the arguments must be a JSON object; send them again"
    return parsed


def _recent(conversation: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the items carried into the next exchange without leading outputs.

    The count is a soft limit at a batched tool-call boundary: up to
    ``_MAX_TOOL_CALLS_PER_TURN`` calls plus their outputs are retained together
    rather than deleting an otherwise valid current turn.
    """
    if len(conversation) <= _HISTORY_LIMIT + 2:
        return [dict(item) for item in conversation]
    tail = list(conversation[-_HISTORY_LIMIT:])
    while tail and tail[0].get("type") in _CONTINUES_A_TURN:
        tail.pop(0)
    return [dict(item) for item in (*conversation[:2], *tail)]


def _short(text: str) -> str:
    """Return one value cut down to something a log line can carry."""
    if len(text) <= _LOGGED_ARGUMENT_CHARACTERS:
        return text
    return f"{text[:_LOGGED_ARGUMENT_CHARACTERS]}…"
