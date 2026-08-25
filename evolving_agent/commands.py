"""Running a command inside the container, under a bound this agent controls.

The container is the isolation boundary — it has the deployment's network mode,
its processor and memory ceilings, and a lifetime the caller ends. What this
module adds inside that boundary is the part nothing outside can supervise: a
command is given no shell, always terminates, and never returns more output than
a model can read.

"Always terminates" means *before the run does*. A runner given the run's budget
never lets a command outlive it, however long the caller asked for: a command
still running when the orchestrator stops the container takes the whole run's
answer with it, and the agent is the only thing in a position to see that coming.
"""

import codecs
import os
import signal
import subprocess  # noqa: S404 - running commands is this module's purpose
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

_DEFAULT_TIMEOUT_SECONDS = 60
_MAX_TIMEOUT_SECONDS = 180
_MAX_OUTPUT_CHARACTERS = 8_000
_SHUTDOWN_SECONDS = 5
"""How long a stopped command is given to let go of its output pipes."""

_READ_CHUNK_CHARACTERS = 8_192
"""A pipe read is deliberately small: command output is not trusted input."""

_LEAST_USEFUL_SECONDS = 1
"""The shortest bound worth starting a command under.

Below it there is no run left to report the result into, so the command is not
started at all — which is a fact the model can act on, rather than a process
killed a moment after it began.
"""

_NO_TIME_LEFT = (
    "This run's time budget is spent, so the command was not started. Report "
    "what you already know instead of running anything further."
)
"""What is reported about a command there was no run left to hold."""


class Budget(Protocol):
    """Whatever knows how much of the run's own time is left."""

    def remaining(self) -> float:
        """Return the seconds the run has before it must stop."""
        ...


@dataclass(frozen=True)
class CommandResult:
    """How one command ended, and what it printed while it ran."""

    command: tuple[str, ...]
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool


class CommandRunner:
    """Runs commands in the workspace, bounded and without a shell."""

    def __init__(
        self,
        cwd: Path,
        *,
        default_timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
        max_timeout_seconds: int = _MAX_TIMEOUT_SECONDS,
        output_limit: int = _MAX_OUTPUT_CHARACTERS,
        budget: Budget | None = None,
    ) -> None:
        """Hold where commands run and the bounds they run under.

        Args:
            cwd: Directory every command is started in.
            default_timeout_seconds: The bound applied when a caller names
                none.
            max_timeout_seconds: The bound no caller may exceed, whatever time
                the run still has.
            output_limit: How many characters of each stream are kept.
            budget: What is left of the run this runner serves, when they serve
                one. No command outlasts it. A runner without one — the stdio
                server attached to by somebody else — is bounded by the maximum
                alone, because the run it belongs to is not this program's.

        """
        self._cwd = cwd
        self._default_timeout_seconds = default_timeout_seconds
        self._max_timeout_seconds = max_timeout_seconds
        self._output_limit = output_limit
        self._budget = budget

    def run(
        self, command: Sequence[str], *, timeout_seconds: int | None = None
    ) -> CommandResult:
        """Run one command to completion or to its bound.

        Output is drained while the child runs, but only bounded beginning and
        ending excerpts are retained. The ending matters for test summaries,
        tracebacks, and compiler diagnostics emitted after verbose progress.
        ``Popen.communicate`` is intentionally not used: it buffers an unlimited
        stream before this class can truncate it, allowing a noisy test or build
        command to exhaust the agent's memory.

        Args:
            command: The program and its arguments. It is passed to the
                operating system as it stands: there is no shell, so no part of
                it is expanded, split or interpreted.
            timeout_seconds: How long it may run; the default bound when none
                is given, and never more than the maximum or what is left of
                the run.

        Returns:
            The exit status and the captured streams, truncated. A command the
            run has no time left for is reported as one that did not start.

        Raises:
            TypeError: If the command is a string rather than a vector, or an
                argument is not a string.
            ValueError: If no program was named.

        """
        argv = _require_argv(command)
        limit = self._bounded_timeout(timeout_seconds)
        if limit is None:
            return CommandResult(argv, None, "", _NO_TIME_LEFT, False)
        try:
            started = subprocess.Popen(  # noqa: S603
                argv, cwd=self._cwd, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", start_new_session=True,
            )
        # ``Popen`` also raises ValueError for OS-level argument defects such
        # as an embedded NUL.  The tool boundary must report that to the
        # model, not turn an otherwise recoverable bad command into a failed
        # session.  ``_require_argv`` already handled the caller-facing
        # ValueErrors (empty or non-string argv) above.
        except (OSError, ValueError) as unrunnable:
            return CommandResult(
                argv, None, "", self._bounded(f"The command could not be run: {unrunnable}"), False
            )
        assert started.stdout is not None and started.stderr is not None
        stdout = _StreamDrain(started.stdout, self._output_limit)
        stderr = _StreamDrain(started.stderr, self._output_limit)
        stdout.start()
        stderr.start()
        timed_out = False
        # Cleanup has one shared, budget-aware allowance.  In particular, a
        # command that consumes the run's final seconds must not buy another
        # ten seconds by leaving children holding its output pipes.
        cleanup_until: float | None = None
        try:
            started.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            cleanup_until = time.monotonic() + self._cleanup_seconds()
            _stop_process_group(started)
            _wait_for_exit(started, _remaining_until(cleanup_until))
        # A normally exited parent can leave a background child holding a pipe.
        # It is no different to a timeout from the agent's point of view: do
        # not wait forever for output that can never be useful.
        if cleanup_until is None:
            cleanup_until = time.monotonic() + self._cleanup_seconds()
        if not _join_drains((stdout, stderr), _remaining_until(cleanup_until)):
            timed_out = True
            _stop_process_group(started)
            _join_drains((stdout, stderr), _remaining_until(cleanup_until))
        captured_stdout = stdout.text()
        captured_stderr = stderr.text()
        if timed_out:
            captured_stderr = _overran_text(limit, captured_stderr)
        return CommandResult(
            argv, None if timed_out else started.returncode,
            captured_stdout, self._bounded(captured_stderr), timed_out,
        )

    def _bounded_timeout(self, timeout_seconds: int | None) -> int | None:
        """Return the bound one command runs under."""
        wanted = self._default_timeout_seconds if timeout_seconds is None else timeout_seconds
        allowed = min(wanted, self._max_timeout_seconds)
        if self._budget is not None:
            allowed = min(allowed, int(self._budget.remaining()))
        return allowed if allowed >= _LEAST_USEFUL_SECONDS else None

    def _bounded(self, stream: str) -> str:
        """Return one captured stream, cut to the length a model is given."""
        return _bounded_text(stream, self._output_limit)

    def _cleanup_seconds(self) -> float:
        """Return the post-command time available without overrunning a run."""
        if self._budget is None:
            return _SHUTDOWN_SECONDS
        return min(_SHUTDOWN_SECONDS, self._budget.remaining())


class _StreamDrain:
    """Drain one subprocess pipe without retaining its unbounded contents."""

    def __init__(self, stream: TextIO, limit: int) -> None:
        self._stream = stream
        self._limit = limit
        # Keep more context from the beginning (command banners and first
        # failure), while reserving enough of the bound for final summaries and
        # tracebacks. Memory remains O(limit), regardless of child output.
        self._head_limit = (limit * 2) // 3
        self._tail_limit = limit - self._head_limit
        self._head_parts: list[str] = []
        self._head_length = 0
        self._tail = ""
        self._total_length = 0
        # ``TextIOWrapper.read(n)`` can wait for all n characters.  Read from
        # its buffered binary stream instead: a parent may have printed useful
        # output and exited while a descendant still holds the pipe open.
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._thread = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def text(self) -> str:
        head = "".join(self._head_parts)
        if self._total_length <= self._limit:
            return head + self._tail
        omitted = self._total_length - len(head) - len(self._tail)
        return _join_excerpts(head, self._tail, omitted)

    def _read(self) -> None:
        binary_stream = self._stream.buffer
        while chunk := binary_stream.read1(_READ_CHUNK_CHARACTERS):
            self._keep(self._decoder.decode(chunk))
        self._keep(self._decoder.decode(b"", final=True))

    def _keep(self, chunk: str) -> None:
        """Retain bounded excerpts while continuing to drain every byte."""
        if not chunk:
            return
        self._total_length += len(chunk)
        remaining_head = self._head_limit - self._head_length
        if remaining_head > 0:
            kept = chunk[:remaining_head]
            self._head_parts.append(kept)
            self._head_length += len(kept)
            chunk = chunk[len(kept):]
        if chunk and self._tail_limit:
            # Chunks and this concatenation are both bounded.
            self._tail = (self._tail + chunk)[-self._tail_limit:]


def _remaining_until(until: float) -> float:
    """Return the remaining part of one shared cleanup allowance."""
    return max(0.0, until - time.monotonic())


def _wait_for_exit(started: "subprocess.Popen[str]", timeout: float) -> None:
    """Reap a stopped process when possible, without extending cleanup."""
    try:
        started.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # SIGKILL normally makes this instantaneous.  If the kernel cannot
        # reap it yet, the bounded daemon pipe readers let the agent report on
        # time rather than waiting indefinitely.
        pass


def _join_drains(drains: Sequence[_StreamDrain], timeout: float) -> bool:
    """Join pipe readers, sharing one small shutdown allowance between them."""
    until = time.monotonic() + timeout
    for drain in drains:
        if not drain.join(_remaining_until(until)):
            return False
    return True


def _join_excerpts(head: str, tail: str, omitted: int) -> str:
    """Make a truncation boundary unmistakable to a model reading output."""
    marker = f"\n... [{omitted} characters omitted] ...\n"
    return head + marker + tail


def _bounded_text(stream: str, limit: int) -> str:
    """Bound already-collected text while preserving its diagnostic ending."""
    if len(stream) <= limit:
        return stream
    head_limit = (limit * 2) // 3
    tail_limit = limit - head_limit
    return _join_excerpts(
        stream[:head_limit],
        stream[-tail_limit:] if tail_limit else "",
        len(stream) - limit,
    )


def _require_argv(command: Sequence[str]) -> tuple[str, ...]:
    """Return the argument vector one command is to be run as."""
    if isinstance(command, str):
        raise TypeError("A command is a list of arguments, not a string: there is no shell to split one. Use [\"python\", \"-m\", \"pytest\"].")
    argv = tuple(command)
    if not argv:
        raise ValueError("A command needs at least the program to run.")
    for argument in argv:
        if not isinstance(argument, str):
            raise TypeError(f"Command arguments must be strings; got {argument!r}.")
    return argv


def _stop_process_group(started: "subprocess.Popen[str]") -> None:
    """Kill a command and every child in its dedicated process group."""
    try:
        # ``start_new_session`` makes the leader PID the process-group ID.
        # Keep using that ID if the leader already exited but a background child
        # still owns a pipe; asking ``getpgid`` for a reaped leader would fail.
        os.killpg(started.pid, signal.SIGKILL)
    except (OSError, ValueError):
        try:
            started.kill()
        except OSError:
            # The leader was already reaped and no group remains.
            pass


def _overran_text(limit: int, stderr: str) -> str:
    """Return what is reported about a command that ran past its bound."""
    explanation = f"The command did not finish within {limit} seconds and was stopped, along with anything it had started."
    printed = stderr.strip()
    return explanation if not printed else f"{explanation}\nWhat it had printed before it was stopped:\n{printed}"
