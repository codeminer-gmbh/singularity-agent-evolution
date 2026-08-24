"""Whether what an improvement run left behind is a usable next iteration.

The orchestrator packages whatever the workspace holds and builds it. Nothing
between here and that build reads the tree for the model, so a syntax error
costs a whole cycle and fails a smoke test nobody learns anything from. The
checks below are the ones the tree will face later, applied while there is still
budget to fix them: it holds what a container needs, and its Python parses. What
the successor *does* is not judged here; that is what the experiment's tests and
evaluators are for.
"""

import ast
import hashlib

from evolving_agent.workspace import Workspace, WorkspaceError

REQUIRED_FILES: tuple[str, ...] = (
    "Dockerfile",
    "main.py",
    "requirements.txt",
    "README.md",
    "RULES.md",
)
"""Build, runtime, and externally required source inputs at the root."""

NONEMPTY_REQUIRED_FILES: tuple[str, ...] = (
    "Dockerfile", "main.py", "README.md", "RULES.md"
)
"""Required files that cannot be empty and still describe a usable successor.

An empty requirements file is valid to pip: a future dependency-free successor
must be allowed to build, provided it retains the file that Docker copies.
"""

_RULES_SHA256 = "6a533930963cd95a961be9db9d8402683c9fb1c31beb8a475cd9fe28d978735e"
"""Digest of the externally immutable runtime contract shipped with this agent."""

_MAX_SCANNED_BYTES = 1_000_000
_PYTHON_SUFFIX = ".py"


def successor_problems(workspace: Workspace) -> tuple[str, ...]:
    """Return everything that stops this tree being a usable next iteration.

    The workspace's model-facing listing is intentionally capped, but this is
    a correctness check. It walks all eligible files so a broken module after
    the first 500 files cannot be published undetected.
    """
    try:
        entries = tuple(workspace.iter_entries())
    except WorkspaceError as unusable:
        return (f"the workspace could not be inspected: {unusable}",)
    if not entries:
        return ("the workspace is empty; a successor needs a complete source tree",)
    present = {entry.relative_path: entry.byte_size for entry in entries}
    problems = [
        f"{required} is missing from the workspace root"
        for required in REQUIRED_FILES
        if required not in present
    ]
    problems.extend(
        f"{required} is empty"
        for required in NONEMPTY_REQUIRED_FILES
        if present.get(required) == 0
    )
    problems.extend(_unparsable(workspace, path) for path in sorted(present))
    problems.append(_changed_rules(workspace, present))
    return tuple(problem for problem in problems if problem)


def _changed_rules(workspace: Workspace, present: dict[str, int]) -> str:
    """Report an altered runtime contract before publishing a successor.

    ``RULES.md`` is not ordinary documentation: the experiment requires it to
    survive byte-for-byte.  Checking its digest here gives a repair round a
    chance to undo an accidental model edit rather than discovering it only
    after the next container is built.
    """
    if "RULES.md" not in present:
        # The missing-file diagnostic above is clearer and sufficient.
        return ""
    try:
        contents = workspace.resolve("RULES.md").read_bytes()
    except (OSError, WorkspaceError) as unreadable:
        return f"RULES.md could not be read: {unreadable}"
    if hashlib.sha256(contents).hexdigest() != _RULES_SHA256:
        return "RULES.md was changed, but the runtime contract is immutable"
    return ""


def _unparsable(workspace: Workspace, relative_path: str) -> str:
    """Return why one Python file cannot be used, or nothing when it can.

    Validation refuses a Python source file too large to parse within its
    explicit safety limit rather than silently accepting unvalidated bytes.
    That is conservative, but is preferable to publishing a tree that may fail
    its first import merely because its invalid tail was outside a preview.
    """
    if not relative_path.endswith(_PYTHON_SUFFIX):
        return ""
    try:
        with workspace.resolve(relative_path).open("rb") as handle:
            source = handle.read(_MAX_SCANNED_BYTES + 1)
    except (OSError, WorkspaceError) as unreadable:
        return f"{relative_path} could not be read: {unreadable}"
    if len(source) > _MAX_SCANNED_BYTES:
        return (
            f"{relative_path} is larger than {_MAX_SCANNED_BYTES} bytes and "
            "cannot be safely syntax-validated"
        )
    try:
        ast.parse(source, filename=relative_path)
    except (SyntaxError, ValueError) as broken:
        return f"{relative_path} does not parse: {broken}"
    return ""
