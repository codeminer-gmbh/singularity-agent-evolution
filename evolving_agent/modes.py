"""The two things this agent is ever started to do, end to end.

An improvement run is asked to leave a successor in the workspace; a probe run
is asked a question and answers it on standard output. Both are the same
machinery — a tool server, a model and a session between them — differing in
what they are told and in what is done with the result.

Two rules run through both. Whatever happens, the run ends with a report rather
than an exception: a model that could not be reached, a tool server that broke,
a session that ran out of steps and a successor that will not parse are all
*results*, and the evidence the orchestrator keeps is only as good as the run's
willingness to state them. And an improvement run never leaves a broken tree
behind: it asks for a repair, and failing that puts back the source it started
from, so the cycle carries an honest "no improvement" rather than a candidate
that cannot be built.
"""

import logging
from dataclasses import dataclass

from evolving_agent.mcp_client import McpClient, McpError, connect
from evolving_agent.model import ModelClient, ModelUnavailableError
from evolving_agent.prompts import (
    final_answer_request,
    improvement_instructions,
    improvement_opening,
    probe_instructions,
    probe_opening,
    repair_opening,
)
from evolving_agent.session import Deadline, SessionOutcome, ToolAgentSession
from evolving_agent.settings import AgentSettings
from evolving_agent.successor import successor_problems
from evolving_agent.workspace import Workspace, WorkspaceError

_LOG = logging.getLogger(__name__)

_MAX_REPAIR_ROUNDS = 2
"""How many times a broken successor is handed back to be fixed.

Each round costs a share of the budget, and a model that has not fixed a syntax
error in two passes is not about to on the third.
"""


@dataclass(frozen=True)
class RunReport:
    """What one run achieved, as the process reports it.

    ``answer`` is what belongs on standard output — the whole of it, since a
    probe's answer is read on its own as evidence. ``detail`` is for standard
    error and the operator.
    """

    succeeded: bool
    answer: str
    detail: str


def run_improvement(settings: AgentSettings) -> RunReport:
    """Leave a successor to this agent in the workspace.

    Args:
        settings: The run as the environment described it.

    Returns:
        Whether a usable successor was left behind, and what happened.

    """
    workspace = Workspace(settings.workspace)
    workspace.prepare()
    restorable = workspace.is_empty()
    if restorable:
        copied = workspace.copy_tree_from(settings.source_root)
        _LOG.info(
            "Initialized the workspace with %s files of this agent's source.", copied
        )
    started_from = workspace.digest()
    outcome, refusal = _improve(settings, workspace)
    problems = successor_problems(workspace)
    if problems:
        return _restored(
            settings, workspace, problems, restorable=restorable, refusal=refusal
        )
    if workspace.digest() == started_from:
        return RunReport(
            succeeded=False,
            answer="No successor was produced: the source is unchanged.",
            detail=_detail(
                "the run left its own source exactly as it found it", outcome, refusal
            ),
        )
    return RunReport(
        succeeded=refusal is None,
        answer=_improvement_answer(outcome),
        detail=_detail("a successor was left in the workspace", outcome, refusal),
    )


def run_probe(settings: AgentSettings) -> RunReport:
    """Answer the question this run was started with.

    Args:
        settings: The run as the environment described it.

    Returns:
        The answer, and whether the run produced one at all.

    """
    workspace = Workspace(settings.workspace)
    workspace.prepare()
    deadline = Deadline(settings.time_budget_seconds)
    try:
        model = ModelClient(settings.model)
        session = _session(model, connect(workspace.root, deadline), deadline, settings)
        outcome = session.run(
            instructions=probe_instructions(),
            opening=probe_opening(settings.task),
        )
    except (ModelUnavailableError, McpError) as unreachable:
        return RunReport(succeeded=False, answer="", detail=str(unreachable))
    except Exception as unexpected:
        # The model and tool protocols are external input.  A response shape a
        # client library does not yet understand must become a failed run, not
        # an uncaught traceback (and, in probe mode, never stdout).
        _LOG.exception("The probe session failed unexpectedly.")
        return RunReport(
            succeeded=False,
            answer="",
            detail=_unexpected_detail("the probe session", unexpected),
        )
    if outcome.finished and outcome.summary.strip():
        return RunReport(
            succeeded=True,
            answer=outcome.summary.strip(),
            detail=f"answered in {outcome.steps} steps",
        )
    return _final_answer(model, settings, outcome)


def _improve(
    settings: AgentSettings, workspace: Workspace
) -> tuple[SessionOutcome | None, str | None]:
    """Run the improvement session, reporting a dependency that failed instead.

    A model that cannot be reached and a tool server that will not publish its
    tools are both reported here rather than raised, so that whatever the
    session did manage to leave in the workspace is still judged, repaired or
    put back by the caller. Unexpected protocol or library failures take the
    same path: validation and restoration must still run after a model has
    already edited files.

    Returns:
        What the session came to, and — when a dependency rather than the work
        itself failed — why it could not run.

    """
    deadline = Deadline(settings.time_budget_seconds)
    try:
        session = _session(
            ModelClient(settings.model),
            connect(workspace.root, deadline),
            deadline,
            settings,
        )
        outcome = session.run(
            instructions=improvement_instructions(),
            opening=improvement_opening(
                settings.task,
                _listing(workspace),
                settings.time_budget_seconds,
                settings.max_steps,
            ),
        )
        return _repaired(workspace, session, deadline, outcome), None
    except (ModelUnavailableError, McpError) as unavailable:
        _LOG.error("The improvement run could not proceed: %s", unavailable)
        return None, str(unavailable)
    except Exception as unexpected:
        _LOG.exception("The improvement session failed unexpectedly.")
        return None, _unexpected_detail("the improvement session", unexpected)


def _session(
    model: ModelClient,
    tools: McpClient,
    deadline: Deadline,
    settings: AgentSettings,
) -> ToolAgentSession:
    """Return the session one run takes its steps through.

    The capabilities are read from the server rather than declared here, and
    they are what becomes the function definitions the model is offered — so
    what the model is told it can do and what the agent can actually do are the
    same list.
    """
    return ToolAgentSession(
        model,
        tools,
        tools.list_tools(),
        deadline=deadline,
        max_steps=settings.max_steps,
    )


def _repaired(
    workspace: Workspace,
    session: ToolAgentSession,
    deadline: Deadline,
    outcome: SessionOutcome,
) -> SessionOutcome:
    """Hand a broken successor back to be fixed, while there is budget for it.

    Returns:
        How the last session ended — the original one when nothing was wrong.

    """
    for round_number in range(1, _MAX_REPAIR_ROUNDS + 1):
        problems = successor_problems(workspace)
        if not problems or deadline.expired():
            return outcome
        _LOG.warning(
            "Repair round %s: the successor has %s problem(s).",
            round_number,
            len(problems),
        )
        outcome = session.run(
            instructions=improvement_instructions(),
            opening=repair_opening(problems),
        )
    return outcome


def _restored(
    settings: AgentSettings,
    workspace: Workspace,
    problems: tuple[str, ...],
    *,
    restorable: bool,
    refusal: str | None,
) -> RunReport:
    """Put the source back when the successor cannot be salvaged.

    Restoring is only possible when this run is what filled the workspace: a
    tree that arrived already populated is somebody else's, and overwriting it
    would destroy work this agent never did.
    """
    listed = "; ".join(problems)
    _LOG.error("The successor is not usable: %s", listed)
    if not restorable:
        return RunReport(
            succeeded=False,
            answer="",
            detail=_with_refusal(
                "the successor is unusable and the pre-existing workspace was not overwritten",
                refusal,
            ),
        )
    try:
        workspace.clear()
        copied = workspace.copy_tree_from(settings.source_root)
    except WorkspaceError as unrestorable:
        return RunReport(
            succeeded=False,
            answer="",
            detail=_with_refusal(
                f"the successor is unusable and restoring the source failed: {unrestorable}",
                refusal,
            ),
        )
    return RunReport(
        succeeded=False,
        answer="",
        detail=_with_refusal(
            f"the successor is unusable; restored {copied} source files", refusal
        ),
    )


def _final_answer(
    model: ModelClient, settings: AgentSettings, outcome: SessionOutcome
) -> RunReport:
    """Ask once more for an answer when the session ran out before giving one.

    The agent's own budget stops it short of the limit the orchestrator holds
    the container to, so there is room for exactly this: one last exchange that
    turns a run which was still working into a run that answered.
    """
    _LOG.warning(
        "The session ended because %s; asking for a final answer.", outcome.reason
    )
    try:
        # Keep the tool observations from the session.  Starting a fresh
        # conversation here used to make a step-limited probe answer the
        # original question blind, discarding precisely the research it spent
        # its steps collecting.  Older/custom SessionOutcome producers may not
        # provide a history, so retain a complete opening as a safe fallback.
        conversation = list(outcome.conversation) or [
            {"role": "system", "content": probe_instructions()},
            {"role": "user", "content": probe_opening(settings.task)},
        ]
        conversation.append({"role": "user", "content": final_answer_request()})
        reply = model.reply(conversation=conversation)
    except ModelUnavailableError as unreachable:
        return RunReport(
            succeeded=False, answer="", detail=f"{outcome.reason}; {unreachable}"
        )
    except Exception as unexpected:
        _LOG.exception("The final probe exchange failed unexpectedly.")
        return RunReport(
            succeeded=False,
            answer="",
            detail=f"{outcome.reason}; {_unexpected_detail('the final exchange', unexpected)}",
        )
    if not reply.text:
        # An empty artifact where a judgment was expected is worse than a run
        # that says it produced nothing, because only one of the two is legible.
        return RunReport(
            succeeded=False,
            answer="",
            detail=f"{outcome.reason}, and the last exchange answered nothing",
        )
    return RunReport(
        succeeded=True,
        answer=reply.text,
        detail=f"answered after {outcome.steps} steps, because {outcome.reason}",
    )


def _listing(workspace: Workspace) -> str:
    """Return the workspace's files as the opening message shows them."""
    entries = workspace.entries()
    if not entries:
        return "(the workspace is empty)"
    return "\n".join(
        f"  {entry.relative_path} ({entry.byte_size} bytes)" for entry in entries
    )


def _improvement_answer(outcome: SessionOutcome | None) -> str:
    """Return what an improvement run prints about what it changed."""
    if outcome is None or not outcome.summary.strip():
        return "A successor was left in the workspace."
    return outcome.summary.strip()


def _detail(headline: str, outcome: SessionOutcome | None, refusal: str | None) -> str:
    """Return the sentence an operator reads about how a run went."""
    if outcome is not None:
        headline = f"{headline} after {outcome.steps} steps, because {outcome.reason}"
    return _with_refusal(headline, refusal)


def _with_refusal(headline: str, refusal: str | None) -> str:
    """Return one detail line, naming the dependency that failed if one did."""
    return headline if refusal is None else f"{headline}; {refusal}"


def _unexpected_detail(where: str, unexpected: Exception) -> str:
    """Return a useful bounded report for an unexpected recoverable failure.

    Exception text is deliberately kept out of stdout; probes reserve that
    channel for an actual answer.  Its class is enough to distinguish a client
    compatibility failure from an unavailable model in the run diagnostics.
    """
    return f"{where} failed unexpectedly ({type(unexpected).__name__})"
