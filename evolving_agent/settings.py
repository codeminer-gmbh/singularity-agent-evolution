"""What one agent run was asked to do, read from the environment it starts in.

The run — its mode, task, and workspace — comes from whoever started the
container. The model comes from the ordinary OpenAI environment:
``OPENAI_API_KEY``, ``OPENAI_BASE_URL`` when the endpoint is not OpenAI's own,
and ``OPENAI_MODEL``. Those are the names every OpenAI client already reads,
which is what lets this image run under an orchestrator, under ``docker run``,
or on a laptop against a local server.

Timing is a property of the image rather than of a run. The agent uses nearly
all of the hour available to a probe and the two hours available to an
improvement, while reserving enough wall time for the one model request that
may already be in flight when its own budget expires.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

_DEFAULT_MODEL_NAME = "gpt-5.6-terra"
_DEFAULT_WORKSPACE = "/workspace"
_DEFAULT_SOURCE_ROOT = "/opt/evolving-agent"


class ConfigurationError(Exception):
    """The environment does not describe a run this agent can take."""


class AgentMode(StrEnum):
    """The two things the orchestrator ever asks an agent to do."""

    IMPROVE = "improve"
    PROBE = "probe"


@dataclass(frozen=True)
class ModelAccess:
    """Which OpenAI-compatible endpoint to ask, and how patiently.

    ``base_url`` is ``None`` for OpenAI itself, which is what the client falls
    back to; anything else — a gateway, a local server, a proxy — states it.
    """

    base_url: str | None
    model_name: str
    timeout_seconds: int
    credential: str | None


@dataclass(frozen=True)
class ModeTiming:
    """How long one mode's run may take, and how patiently it asks the model."""

    time_budget_seconds: int
    model_timeout_seconds: int
    max_steps: int


TIMING: Mapping[AgentMode, ModeTiming] = {
    AgentMode.IMPROVE: ModeTiming(
        # The runtime stops us at about 7,200 seconds.  A model request may be
        # entered immediately before this budget expires, so leave 400 seconds
        # for its 360-second timeout and process shutdown.
        time_budget_seconds=6800, model_timeout_seconds=360, max_steps=40
    ),
    AgentMode.PROBE: ModeTiming(
        # Likewise, fit one 240-second final request inside the roughly
        # 3,600-second probe deadline, with a minute for shutdown overhead.
        time_budget_seconds=3300, model_timeout_seconds=240, max_steps=12
    ),
}
"""What each mode runs under.

The deployment stops an improvement container after about two hours and a
probe after about one hour. A session checks this budget before starting each
exchange, but an exchange already started cannot be interrupted safely. Each
budget therefore leaves room for that final request at the corresponding model
timeout. Commands receive the same shared budget and cannot use this reserve.

The model timeout is what a *reasoning* model has to answer one exchange in,
not what a round trip costs. It must be long enough for a model to inspect and
use tools, but the total budget must still leave room for it at the runtime
boundary.
"""


@dataclass(frozen=True)
class AgentSettings:
    """One run of this agent, exactly as the environment described it."""

    mode: AgentMode
    task: str
    workspace: Path
    source_root: Path
    model: ModelAccess
    time_budget_seconds: int
    max_steps: int


def from_environment(environ: Mapping[str, str] | None = None) -> AgentSettings:
    """Read one run's settings out of the environment the agent started in.

    Args:
        environ: The environment to read; this process's own when none is
            given.

    Returns:
        The settings of the run that was asked for.

    Raises:
        ConfigurationError: If the mode is missing or unknown, or the task is
            blank. Both are the caller's side of the contract, so a run that
            cannot honour them refuses at once rather than answering a question
            nobody asked.

    """
    source = os.environ if environ is None else environ
    mode = _mode(source.get("AGENT_MODE", "").strip())
    task = source.get("AGENT_TASK", "").strip()
    if not task:
        raise ConfigurationError(
            "AGENT_TASK is empty; there is nothing for this run to work on."
        )
    timing = TIMING[mode]
    return AgentSettings(
        mode=mode,
        task=task,
        workspace=Path(source.get("AGENT_WORKSPACE", "").strip() or _DEFAULT_WORKSPACE),
        source_root=Path(
            source.get("AGENT_SOURCE_ROOT", "").strip() or _DEFAULT_SOURCE_ROOT
        ),
        model=ModelAccess(
            base_url=source.get("OPENAI_BASE_URL", "").strip() or None,
            model_name=source.get("OPENAI_MODEL", "").strip() or _DEFAULT_MODEL_NAME,
            timeout_seconds=timing.model_timeout_seconds,
            credential=source.get("OPENAI_API_KEY", "").strip() or None,
        ),
        time_budget_seconds=timing.time_budget_seconds,
        max_steps=timing.max_steps,
    )


def _mode(value: str) -> AgentMode:
    """Return the mode the caller asked for.

    Raises:
        ConfigurationError: If the mode is absent or is one this agent does not
            implement.

    """
    try:
        return AgentMode(value)
    except ValueError as unknown:
        raise ConfigurationError(
            f"AGENT_MODE must be one of "
            f"{', '.join(member.value for member in AgentMode)}; got {value!r}."
        ) from unknown
