"""Whether what an improvement run left behind is a usable next iteration.

The orchestrator packages whatever the workspace holds and builds it.  The
model-facing workspace listing is deliberately capped, but publication checks
must not inherit that cap: a bad Python file after the first 500 entries still
breaks the image.  These checks therefore walk the whole contained source tree.
"""

import ast

from evolving_agent.workspace import Workspace, WorkspaceError

REQUIRED_FILES: tuple[str, ...] = ("Dockerfile", "main.py")
_MAX_SCANNED_BYTES = 1_000_000
_PYTHON_SUFFIX = ".py"
_MAX_REPORTED_PROBLEMS = 100


def successor_problems(workspace: Workspace) -> tuple[str, ...]:
    """Return bounded, stable diagnostics for everything that prevents publication.

    Validation itself is not bounded by the model listing limit.  Diagnostics
    are bounded, however, so a tree containing thousands of broken generated
    files cannot consume the repair prompt before the model sees the first
    actionable error.
    """
    found_any = False
    sizes: dict[str, int] = {}
    problems: list[str] = []
    try:
        for entry in workspace.iter_entries():
            found_any = True
            if entry.relative_path in REQUIRED_FILES:
                sizes[entry.relative_path] = entry.byte_size
            problem = _unparsable(workspace, entry.relative_path)
            if problem and len(problems) < _MAX_REPORTED_PROBLEMS:
                problems.append(problem)
    except WorkspaceError as inaccessible:
        return (f"the workspace could not be inspected: {inaccessible}",)

    if not found_any:
        return ("the workspace is empty; a successor needs a complete source tree",)
    required_problems = [
        f"{required} is missing from the workspace root"
        for required in REQUIRED_FILES
        if required not in sizes
    ]
    required_problems.extend(
        f"{required} is empty"
        for required in REQUIRED_FILES
        if sizes.get(required) == 0
    )
    # Put root-level requirements first: they make a tree runnable at all.
    return tuple((required_problems + problems)[:_MAX_REPORTED_PROBLEMS])


def _unparsable(workspace: Workspace, relative_path: str) -> str:
    """Return why one Python file cannot be used, or nothing when it can."""
    if not relative_path.endswith(_PYTHON_SUFFIX):
        return ""
    try:
        with workspace.resolve(relative_path).open("rb") as handle:
            source = handle.read(_MAX_SCANNED_BYTES)
    except (OSError, WorkspaceError) as unreadable:
        return f"{relative_path} could not be read: {unreadable}"
    if len(source) >= _MAX_SCANNED_BYTES:
        return ""
    try:
        ast.parse(source, filename=relative_path)
    except (SyntaxError, ValueError) as broken:
        return f"{relative_path} does not parse: {broken}"
    return ""
