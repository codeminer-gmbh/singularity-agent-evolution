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
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evolving_agent.mcp_client import McpClient, McpError, connect
from evolving_agent.model import ModelClient, ModelUnavailableError
from evolving_agent.prompts import (
    final_answer_request,
    improvement_instructions,
    improvement_opening,
    probe_instructions,
    probe_opening,
    probe_review_request,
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

    A populated workspace is a valid way to start an improvement run: it may
    already be the current source tree rather than an empty output mount.  In
    that case retain a private copy before allowing edits.  Otherwise a failed
    validation could leave a half-edited tree behind merely because this run
    did not create the initial files.
    """
    workspace = Workspace(settings.workspace)
    workspace.prepare()
    initialized_here = workspace.is_empty()
    with tempfile.TemporaryDirectory(prefix="evolving-agent-backup-") as temporary:
        backup: Workspace | None = None
        if initialized_here:
            copied = workspace.copy_tree_from(settings.source_root)
            _LOG.info(
                "Initialized the workspace with %s files of this agent's source.", copied
            )
        else:
            backup = _backup_workspace(workspace, Path(temporary))
        started_from = workspace.digest()
        try:
            outcome, refusal = _improve(settings, workspace)
            problems = successor_problems(workspace)
            if problems:
                return _restored(
                    settings,
                    workspace,
                    problems,
                    initialized_here=initialized_here,
                    backup=backup,
                    refusal=refusal,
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
        except Exception as unexpected:
            # The model and MCP failures expected during a run are converted to
            # outcomes by _improve and the session.  This protects the same
            # transaction against a new adapter bug or an unexpected validator
            # failure after the model has already edited files.  Do not catch
            # BaseException: shutdown and interruption must not be delayed by
            # restoration work.
            description = str(unexpected) or type(unexpected).__name__
            _LOG.exception("The improvement run stopped unexpectedly; restoring source.")
            return _restored(
                settings,
                workspace,
                (f"the improvement run stopped unexpectedly ({description})",),
                initialized_here=initialized_here,
                backup=backup,
                refusal=None,
            )


def _backup_workspace(workspace: Workspace, temporary: Path) -> Workspace:
    """Copy a pre-existing source tree outside the writable workspace.

    The backup uses the same eligible-file rules as source initialization, so
    restoration cannot accidentally follow links supplied by the workspace.
    It exists only for this run and is never published with the successor.
    """
    backup = Workspace(temporary / "source")
    backup.prepare()
    copied = backup.copy_tree_from(workspace.root)
    _LOG.info("Backed up %s existing workspace files before editing.", copied)
    return backup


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
    if outcome.finished and outcome.summary.strip():
        answer, reviewed = _review_probe_answer(
            model,
            outcome.summary.strip(),
            outcome.conversation,
            deadline,
        )
        suffix = " and one final review" if reviewed else ""
        return RunReport(
            succeeded=True,
            answer=answer,
            detail=f"answered in {outcome.steps} steps{suffix}",
        )
    return _final_answer(model, settings, outcome, deadline)


def _improve(
    settings: AgentSettings, workspace: Workspace
) -> tuple[SessionOutcome | None, str | None]:
    """Run the improvement session, reporting a dependency that failed instead.

    A model that cannot be reached and a tool server that will not publish its
    tools are both reported here rather than raised, so that whatever the
    session did manage to leave in the workspace is still judged, repaired or
    put back by the caller.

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
        return _repaired(
            workspace, session, deadline, outcome, max_steps=settings.max_steps
        ), None
    except (ModelUnavailableError, McpError) as unavailable:
        _LOG.error("The improvement run could not proceed: %s", unavailable)
        return None, str(unavailable)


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
    *,
    max_steps: int,
) -> SessionOutcome:
    """Hand a broken successor back to be fixed, while there is budget for it.

    Returns:
        How the last session ended — the original one when nothing was wrong.

    """
    used_steps = outcome.steps
    for round_number in range(1, _MAX_REPAIR_ROUNDS + 1):
        problems = successor_problems(workspace)
        remaining_steps = max(0, max_steps - used_steps)
        if not problems or deadline.expired() or not remaining_steps:
            return outcome
        _LOG.warning(
            "Repair round %s: the successor has %s problem(s).",
            round_number,
            len(problems),
        )
        outcome = session.run(
            instructions=improvement_instructions(),
            opening=repair_opening(problems),
            max_steps=remaining_steps,
        )
        used_steps += outcome.steps
    return outcome


def _restored(
    settings: AgentSettings,
    workspace: Workspace,
    problems: tuple[str, ...],
    *,
    initialized_here: bool,
    backup: Workspace | None,
    refusal: str | None,
) -> RunReport:
    """Put the source that this run started from back after failed validation."""
    listed = "; ".join(problems)
    _LOG.error("The successor is not usable: %s", listed)
    try:
        workspace.clear()
        source = settings.source_root if initialized_here else backup.root if backup else None
        if source is None:
            raise WorkspaceError("no backup of the original workspace is available")
        restored = workspace.copy_tree_from(source)
    except WorkspaceError as unrestorable:
        return RunReport(
            succeeded=False,
            answer="No usable successor was produced.",
            detail=(
                f"the successor is not usable ({listed}) and the source could "
                f"not be put back: {unrestorable}"
            ),
        )
    _LOG.info("Put %s files of the original source back in the workspace.", restored)
    return RunReport(
        succeeded=False,
        answer="No successor was produced: the source was put back unchanged.",
        detail=_with_refusal(
            f"the successor was discarded and the source restored: {listed}", refusal
        ),
    )


def _final_answer(
    model: ModelClient,
    settings: AgentSettings,
    outcome: SessionOutcome,
    deadline: Deadline,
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
    if not reply.text.strip():
        # An empty artifact where a judgment was expected is worse than a run
        # that says it produced nothing, because only one of the two is legible.
        return RunReport(
            succeeded=False,
            answer="",
            detail=f"{outcome.reason}, and the last exchange answered nothing",
        )
    # Do not review this answer again.  This is already the emergency,
    # tool-free synthesis exchange reserved for a session that exhausted its
    # budget; adding another could overrun the orchestrator's final headroom.
    return RunReport(
        succeeded=True,
        answer=reply.text.strip(),
        detail=f"answered after {outcome.steps} steps, because {outcome.reason}",
    )


def _review_probe_answer(
    model: ModelClient,
    candidate: str,
    history: Sequence[Mapping[str, Any]],
    deadline: Deadline,
) -> tuple[str, bool]:
    """Conservatively audit a probe answer without risking a good candidate.

    A second, tool-free pass has a different objective from the exploratory
    tool loop: inspect the proposed deliverable for unsupported conclusions,
    omissions, and presentation errors.  It is strictly best effort.  A late,
    unavailable, empty, or protocol-confused reviewer can never turn a
    successful probe into one that emits no answer.
    """
    if deadline.expired():
        _LOG.info("Skipping answer review because the probe budget is spent.")
        return candidate, False
    conversation = list(history)
    conversation.append({"role": "user", "content": probe_review_request()})
    try:
        reply = model.reply(conversation=conversation)
    except Exception:
        # This optional quality pass sits after a complete answer.  Keep the
        # answer even for an unexpected compatible-gateway or adapter defect;
        # main's broad recovery would otherwise discard valuable completed
        # work merely because refinement failed.
        _LOG.exception("The optional final answer review failed; using the candidate.")
        return candidate, False
    reviewed = reply.text.strip()
    if not reviewed or reply.tool_calls:
        _LOG.warning(
            "The optional answer review was empty or requested unavailable tools; "
            "using the candidate."
        )
        return candidate, False
    return reviewed, True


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
