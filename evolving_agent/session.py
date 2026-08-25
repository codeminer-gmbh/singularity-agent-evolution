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
import math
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
_MAX_TOOL_CALLS_PER_STEP = 16
"""Most tool calls executed from one model exchange.

A step is bounded by exchanges, not by the number of calls a provider happens
to put in one response.  Without this separate limit, one malformed or overly
enthusiastic response can turn a single step into unbounded filesystem and
command work.  Calls beyond the limit still receive protocol-required result
items, but are not executed and the model can schedule them in a later step.
"""
_LOGGED_ARGUMENT_CHARACTERS = 200
_MAX_ARGUMENT_CHARACTERS = 200_000
"""Largest JSON tool argument payload accepted from one model response.

A tool call may legitimately contain a source file, so this is deliberately far
larger than a log line or an observation.  It still bounds parsing work from a
malformed gateway response before ``json.loads`` allocates a large object.
"""

_TOOL_RESULT = "function_call_output"
_EMPTY_REPLY_NUDGE = (
    "Your previous response contained neither an answer nor a tool call. "
    "Give the complete answer now, or use a tool if more work is necessary."
)

_CONTINUES_A_TURN = frozenset({"function_call", _TOOL_RESULT})
"""The item kinds that only mean anything alongside the rest of their turn.

A tool call and its result refer to each other by an identifier, and either one
without the other refers to nothing — which every provider rejects. Trimming the
history therefore cuts back to where a turn starts rather than to a count.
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
        """Hold the model, the tools and the bounds one session runs under.

        Args:
            model: Who is asked what to do next.
            tools: The published capabilities the steps are taken through.
            published: Those capabilities as the server described them, which
                is what the model is offered.
            deadline: When the session stops asking for another step.
            max_steps: How many steps it may take at most.

        """
        self._model = model
        self._tools = tools
        self._schemas = tool_schemas(published)
        self._deadline = deadline
        self._max_steps = max_steps

    def run(
        self, *, instructions: str, opening: str, max_steps: int | None = None
    ) -> SessionOutcome:
        """Take steps until the model answers, or a bound is reached.

        Args:
            instructions: The system instruction the session is held under.
            opening: The first message, describing the work.
            max_steps: An optional smaller exchange limit for this run.  It is
                used when a repair continues an improvement session, so the
                run as a whole cannot spend more exchanges than it promised.

        Returns:
            How the session ended and what it reported.

        Raises:
            ModelUnavailableError: If the model could not be reached at all.
                Nothing the agent does can make a missing model answer, so this
                is the run's result rather than something to work around.

        """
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
                # An output made only of reasoning (or another non-text item)
                # is not a usable answer.  Preserve it, including encrypted
                # reasoning, then let the model recover rather than claiming a
                # successful run whose stdout is blank.
                _LOG.warning("Step %s: the model gave no answer or tool call", steps)
                conversation.extend(dict(item) for item in reply.output)
                conversation.append({"role": "user", "content": _EMPTY_REPLY_NUDGE})
                continue
            # The turn goes back as the model made it — the calls it asked for
            # and the reasoning behind them — and each result follows, carrying
            # the identifier that says which call it belongs to.
            conversation.extend(dict(item) for item in reply.output)
            conversation.extend(
                {
                    "type": _TOOL_RESULT,
                    "call_id": call.identifier,
                    "output": (
                        self._observe(steps, call)
                        if position <= _MAX_TOOL_CALLS_PER_STEP
                        else _deferred_call_observation(position)
                    ),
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

    def _observe(self, step: int, call: ToolCall) -> str:
        """Take one step and return what the model is told about it.

        Every way a step can go wrong is a sentence the model reads and can act
        on, including the tool boundary breaking under an argument the server
        did not expect. A run that raised there would take with it the report it
        owes the orchestrator — and, in improvement mode, the restore that keeps
        a half-written tree out of the next cycle.
        """
        _LOG.info("Step %s: %s %s", step, call.name, _short(call.arguments))
        arguments = _arguments(call.arguments)
        if isinstance(arguments, str):
            return f"[error] {arguments}"
        try:
            outcome = self._tools.call(call.name, arguments)
            # ``Tools`` promises a ToolOutcome, but keep a faulty tool adapter
            # from terminating the entire model session.  The model can often
            # retry with different arguments or choose another tool, whereas a
            # traceback here loses both that opportunity and an improvement
            # run's normal validation/restore path.
            text = outcome.text[:_OBSERVATION_LIMIT] or "(no output)"
            return f"[error] {text}" if outcome.is_error else text
        except McpError as broken:
            _LOG.warning("Step %s: the tool boundary failed: %s", step, broken)
            return f"[error] {broken}"
        except Exception as unexpected:
            # Do not catch BaseException: interruption and process shutdown
            # must still have their usual meaning.  This is a last-resort
            # boundary around third-party/custom tool implementations.
            description = str(unexpected) or type(unexpected).__name__
            _LOG.exception("Step %s: tool %s failed unexpectedly", step, call.name)
            return (
                "[error] the tool call failed unexpectedly "
                f"({description[:_OBSERVATION_LIMIT]}); try another approach"
            )


def _deferred_call_observation(position: int) -> str:
    """Return the result for a call this exchange was too large to execute.

    Responses requires one ``function_call_output`` for every call in the
    carried turn.  Returning an ordinary tool error keeps that turn valid and
    gives the model an actionable instruction instead of silently losing a
    call identifier.
    """
    return (
        "[error] this was tool call "
        f"{position}, beyond the {_MAX_TOOL_CALLS_PER_STEP}-call limit for one "
        "step; request it again in a later step"
    )


def _arguments(raw: str) -> dict[str, Any] | str:
    """Return one call's arguments, or the sentence saying why they are unusable.

    A model that produced arguments which are not a JSON object has made a
    mistake it can correct, so it is told about it in the tool's own result
    rather than having the run end.
    """
    if not isinstance(raw, str):
        return "the arguments are not JSON text; send an object again"
    if len(raw) > _MAX_ARGUMENT_CHARACTERS:
        return (
            "the arguments are too large to process; split the work into "
            "smaller tool calls"
        )
    try:
        parsed = json.loads(raw or "{}")
    except (ValueError, RecursionError) as malformed:
        # A deeply nested JSON value raises RecursionError in CPython rather
        # than JSONDecodeError.  It is still bad model input, not a reason to
        # abandon a probe answer or an improvement restoration.
        return f"the arguments are not valid JSON ({malformed}); send them again"
    if not isinstance(parsed, dict):
        return "the arguments must be a JSON object; send them again"
    if not _json_finite(parsed):
        # Python's decoder deliberately accepts the JavaScript extensions NaN
        # and Infinity.  Function-call arguments nevertheless cross a JSON
        # protocol boundary, where those values have no portable meaning (and
        # some adapters serialize them differently).  Treat them as malformed
        # model input before a tool sees a surprising float.
        return "the arguments must contain only finite JSON numbers; send them again"
    return parsed


def _json_finite(value: Any) -> bool:
    """Return whether a decoded JSON value contains no NaN or infinity.

    This is iterative so an unusually deep, but decoder-accepted, object does
    not turn recovery from malformed arguments into another RecursionError.
    """
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, float) and not math.isfinite(current):
            return False
        if isinstance(current, dict):
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
    return True


def _recent(conversation: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the items carried into the next exchange.

    The tail is cut back to where a turn begins. A tool call and its result name
    each other, so a tail that opens on either half of a pair opens on something
    that refers to an item no longer there — which every provider rejects.  One
    unusually large newest tool turn is retained whole rather than discarded;
    protocol validity and the model's observations matter more than a strict
    item count in that exceptional case.
    """
    if len(conversation) <= _HISTORY_LIMIT + 2:
        return [dict(item) for item in conversation]
    start = max(2, len(conversation) - _HISTORY_LIMIT)
    # Keep the whole newest tool turn when its paired items alone exceed the
    # normal history allowance.  Dropping every item in that turn is bounded,
    # but leaves the model with neither the observations nor an explanation of
    # calls deliberately deferred by the per-step execution limit.
    while start > 2 and conversation[start].get("type") in _CONTINUES_A_TURN:
        start -= 1
    return [dict(item) for item in (*conversation[:2], *conversation[start:])]


def _short(text: str) -> str:
    """Return one value cut down to something a log line can carry."""
    if len(text) <= _LOGGED_ARGUMENT_CHARACTERS:
        return text
    return f"{text[:_LOGGED_ARGUMENT_CHARACTERS]}…"
