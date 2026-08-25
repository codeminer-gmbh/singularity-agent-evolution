"""Whether what an improvement run left behind is a usable next iteration.

The orchestrator packages whatever the workspace holds and builds it. Nothing
between here and that build reads the tree for the model, so a syntax error
costs a whole cycle and fails a smoke test nobody learns anything from. The
checks below are the inexpensive, deterministic checks the tree will face
later: it holds the build inputs, describes a start command, and its Python
parses. What the successor *does* is not judged here; that is what the
experiment's tests and evaluators are for.
"""

import ast
import hashlib
from collections.abc import Mapping

from evolving_agent.workspace import Workspace, WorkspaceError

REQUIRED_FILES: tuple[str, ...] = (
    "Dockerfile",
    "main.py",
    "requirements.txt",
    "README.md",
    "RULES.md",
)
"""Build, runtime, and contract inputs that every iteration must retain at its root.

``README.md`` remains the documented entry point for a future iteration, while
``RULES.md`` is the externally enforced contract it must be able to read.  They
are build-independent but not optional source artifacts: accepting a candidate
that deleted either would violate the iteration contract before it was started."""

NONEMPTY_REQUIRED_FILES: tuple[str, ...] = (
    "Dockerfile",
    "main.py",
    "README.md",
    "RULES.md",
)
"""Required files that cannot be empty and still describe a runnable iteration.

An empty requirements file is valid to pip: a future dependency-free successor
must be allowed to build, provided it retains the file that Docker copies.
Unlike it, the entry-point documentation and runtime contract have no useful
empty form.
"""

_MAX_SCANNED_BYTES = 1_000_000
_PYTHON_SUFFIX = ".py"


def successor_problems(
    workspace: Workspace, *, preserved_file_hashes: Mapping[str, str] | None = None
) -> tuple[str, ...]:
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
    # A nonempty text file is not necessarily a Docker build recipe. Catch the
    # two structural omissions that otherwise guarantee a failed build or a
    # container that cannot start this agent with no arguments. This is not a
    # replacement for docker build: Docker's full grammar deliberately remains
    # the builder's responsibility.
    if present.get("Dockerfile", 0) > 0:
        problems.extend(_dockerfile_problems(workspace))
    problems.extend(_unparsable(workspace, path) for path in sorted(present))
    if preserved_file_hashes:
        problems.extend(
            _preserved_file_problem(workspace, path, expected)
            for path, expected in preserved_file_hashes.items()
        )
    return tuple(problem for problem in problems if problem)


def file_hash(workspace: Workspace, relative_path: str) -> str:
    """Return a streaming SHA-256 digest for one contained source file.

    This deliberately reads the whole file rather than using model-facing read
    limits.  It is used to protect small immutable contract files during an
    improvement transaction without placing their contents in a prompt.
    """
    digest = hashlib.sha256()
    try:
        with workspace.resolve(relative_path).open("rb") as handle:
            while chunk := handle.read(64 * 1024):
                digest.update(chunk)
    except (OSError, WorkspaceError) as unreadable:
        raise WorkspaceError(f"{relative_path} could not be hashed: {unreadable}") from unreadable
    return digest.hexdigest()


def _preserved_file_problem(workspace: Workspace, relative_path: str, expected: str) -> str:
    try:
        actual = file_hash(workspace, relative_path)
    except WorkspaceError as unreadable:
        return f"{relative_path} could not be checked for preservation: {unreadable}"
    if actual != expected:
        return f"{relative_path} was changed even though it is an immutable contract file"
    return ""


def _dockerfile_problems(workspace: Workspace) -> tuple[str, ...]:
    """Return basic Dockerfile omissions that make this image unusable.

    Docker requires a ``FROM`` instruction. In addition, this program's
    runtime contract starts the resulting image without arguments, so the
    recipe must explicitly provide a ``CMD`` or ``ENTRYPOINT`` rather than
    accidentally relying on an arbitrary base image default. Instructions are
    identified only at the start of Dockerfile logical lines, avoiding a false
    match for text such as ``RUN echo FROM``.
    """
    try:
        with workspace.resolve("Dockerfile").open("rb") as handle:
            source = handle.read(_MAX_SCANNED_BYTES + 1)
    except (OSError, WorkspaceError) as unreadable:
        return (f"Dockerfile could not be read: {unreadable}",)
    if len(source) > _MAX_SCANNED_BYTES:
        return (
            f"Dockerfile is larger than {_MAX_SCANNED_BYTES} bytes and cannot be safely validated",
        )
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError as invalid:
        return (f"Dockerfile is not UTF-8 text: {invalid}",)

    instructions = _docker_instruction_lines(text)
    keywords = {keyword for keyword, _ in instructions}
    problems: list[str] = []
    if "FROM" not in keywords:
        problems.append("Dockerfile has no FROM instruction")
    if not {"CMD", "ENTRYPOINT"}.intersection(keywords):
        problems.append("Dockerfile has no CMD or ENTRYPOINT for a no-argument start")
    # A bare instruction is not a usable instruction: Docker will reject it
    # during the build.  Check every occurrence, not just whether another
    # valid-looking occurrence exists later in a multi-stage recipe.
    for keyword, argument in instructions:
        if keyword in {"FROM", "CMD", "ENTRYPOINT"} and not argument:
            problems.append(f"Dockerfile has a {keyword} instruction without an argument")
    return tuple(problems)


def _docker_instructions(source: str) -> set[str]:
    """Find instruction keywords at Dockerfile logical-line starts.

    Kept as a small public helper for callers that only need the old set view;
    validation itself also needs each instruction's argument.
    """
    return {keyword for keyword, _ in _docker_instruction_lines(source)}


def _docker_instruction_lines(source: str) -> tuple[tuple[str, str], ...]:
    """Parse lightweight Dockerfile logical lines without mistaking continuations.

    Docker permits a parser directive such as ``# escape=` `` before the first
    instruction.  Respecting it matters here: treating a literal backslash as
    a continuation under that directive can hide a later CMD and wrongly
    discard a valid successor.  This is intentionally not a complete Docker
    grammar; it extracts only instruction heads and their joined arguments.
    """
    escape = "\\"
    logical = ""
    found: list[tuple[str, str]] = []
    saw_instruction = False
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            directive = stripped[1:].strip()
            if not saw_instruction and directive.lower().startswith("escape="):
                requested = directive.split("=", 1)[1].strip()
                if requested in {"\\", "`"}:
                    escape = requested
            continue
        saw_instruction = True
        continues = stripped.endswith(escape)
        piece = stripped[:-1].rstrip() if continues else stripped
        logical = f"{logical} {piece}".strip() if logical else piece
        if continues:
            continue
        parts = logical.split(None, 1)
        found.append((parts[0].upper(), parts[1].strip() if len(parts) > 1 else ""))
        logical = ""
    # An unterminated continuation will be rejected by Docker.  Represent its
    # partial instruction too, so a bare FROM/CMD/ENTRYPOINT is not accepted.
    if logical:
        parts = logical.split(None, 1)
        found.append((parts[0].upper(), parts[1].strip() if len(parts) > 1 else ""))
    return tuple(found)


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
