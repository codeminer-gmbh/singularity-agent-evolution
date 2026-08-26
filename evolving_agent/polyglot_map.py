"""Conservative structural maps for JavaScript/TypeScript, Go, and Rust.

These scanners never execute source or require a project's compiler.  They are
not parsers: they deliberately recognize only declaration forms that can be
located reliably after comments and strings have been masked.  This gives the
agent useful architecture-level navigation in mixed-language repositories while
leaving Python's richer map to the standard-library AST.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from .code_map import Symbol
from .workspace import Workspace, WorkspaceError

MAX_SOURCE_BYTES = 2_000_000
SOURCE_SUFFIXES = frozenset(
    {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".go", ".rs"}
)


def _mask(source: str) -> str:
    """Blank C-family comments and quoted content, retaining offsets/newlines."""
    output = list(source)
    index = 0
    state: str | None = None
    quote = ""
    while index < len(source):
        char = source[index]
        following = source[index + 1] if index + 1 < len(source) else ""
        if state == "line":
            if char == "\n":
                state = None
            else:
                output[index] = " "
            index += 1
        elif state == "block":
            if char == "*" and following == "/":
                output[index] = output[index + 1] = " "
                index += 2
                state = None
            else:
                if char != "\n":
                    output[index] = " "
                index += 1
        elif state == "string":
            if char == "\\":
                output[index] = " "
                if following:
                    if following != "\n":
                        output[index + 1] = " "
                    index += 2
                else:
                    index += 1
            elif char == quote:
                output[index] = " "
                index += 1
                state = None
            else:
                if char != "\n":
                    output[index] = " "
                index += 1
        elif char == "/" and following == "/":
            output[index] = output[index + 1] = " "
            index += 2
            state = "line"
        elif char == "/" and following == "*":
            output[index] = output[index + 1] = " "
            index += 2
            state = "block"
        elif char in {'"', "'", "`"}:
            output[index] = " "
            quote = char
            state = "string"
            index += 1
        else:
            index += 1
    return "".join(output)


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _closing_brace(masked: str, opening: int) -> int | None:
    """Return the brace paired with *opening*, or None for malformed input."""
    if opening < 0 or opening >= len(masked) or masked[opening] != "{":
        return None
    depth = 0
    for index in range(opening, len(masked)):
        if masked[index] == "{":
            depth += 1
        elif masked[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _body_end(masked: str, offset: int) -> int:
    opening = masked.find("{", offset)
    semicolon = masked.find(";", offset, opening if opening >= 0 else len(masked))
    if opening < 0 or semicolon >= 0:
        return _line(masked, offset)
    closing = _closing_brace(masked, opening)
    return _line(masked, closing if closing is not None else opening)


def _brace_depth(masked: str, start: int, offset: int) -> int:
    """Brace depth in a masked region; useful for rejecting nested lookalikes."""
    return masked.count("{", start, offset) - masked.count("}", start, offset)


def _clean(text: str, limit: int = 320) -> str:
    text = " ".join(text.strip().split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _header(source: str, start: int) -> str:
    ending = min(len(source), start + 1_000)
    for marker in ("{", ";", "\n"):
        found = source.find(marker, start, ending)
        if found >= 0:
            ending = min(ending, found)
    return _clean(source[start:ending])


def _symbol(
    path: str,
    source: str,
    masked: str,
    match: re.Match[str],
    kind: str,
    name: str,
    *,
    body: bool = True,
    detail: str | None = None,
) -> Symbol:
    line = _line(masked, match.start())
    rendered = _clean(detail) if detail is not None else _header(source, match.start())
    if rendered and not rendered.startswith("("):
        rendered = " — " + rendered
    return Symbol(
        path, line, _body_end(masked, match.start()) if body else line,
        kind, name, rendered,
    )


def _absolute_match(masked: str, start: int, length: int) -> re.Match[str]:
    match = re.compile(re.escape(masked[start:start + length])).match(masked, start)
    assert match is not None
    return match


def _javascript(path: str, source: str, masked: str) -> list[Symbol]:
    symbols: list[Symbol] = []
    types = re.compile(
        r"(?m)^[ \t]*(?:export\s+(?:default\s+)?)?(?:declare\s+)?"
        r"(class|interface|enum|namespace|type)\s+([A-Za-z_$][\w$]*)"
    )
    line_starts = [0, *(match.end() for match in re.finditer("\n", masked))]
    for match in types.finditer(masked):
        kind, name = match.groups()
        body = kind != "type"
        parent = _symbol(path, source, masked, match, kind, name, body=body)
        symbols.append(parent)
        if kind != "class" or parent.end_line <= parent.line:
            continue
        opening = masked.find("{", match.end())
        close_offset = (
            line_starts[parent.end_line]
            if parent.end_line < len(line_starts) else len(masked)
        )
        class_body = masked[opening + 1:close_offset]
        methods = re.compile(
            r"(?m)^[ \t]*(?:(?:public|private|protected|static|async|abstract|readonly|get|set)\s+)*"
            r"([A-Za-z_$][\w$]*)\s*(?:<[^\n>{}]+>)?\s*(\([^\n{};]*\))"
            r"\s*(?::[^\n{]+)?\s*\{"
        )
        for method in methods.finditer(class_body):
            method_name = method.group(1)
            # Anchoring at a line is not enough: call expressions and nested
            # functions inside a method can look exactly like declarations.
            if (
                method_name in {"if", "for", "while", "switch", "catch"}
                or _brace_depth(class_body, 0, method.start()) != 0
            ):
                continue
            absolute = opening + 1 + method.start()
            exact = _absolute_match(masked, absolute, len(method.group(0)))
            symbols.append(_symbol(
                path, source, masked, exact, "method", f"{name}.{method_name}",
                detail=method.group(2),
            ))

    functions = re.compile(
        r"(?m)^[ \t]*(?:export\s+(?:default\s+)?)?"
        r"(?:(async)\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*(\([^\n{;]*\))"
    )
    for match in functions.finditer(masked):
        symbols.append(_symbol(
            path, source, masked, match,
            "async function" if match.group(1) else "function",
            match.group(2), detail=match.group(3),
        ))
    arrows = re.compile(
        r"(?m)^[ \t]*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)"
        r"(?:\s*:[^=\n]+)?\s*=\s*(?:(async)\s+)?"
        r"(\([^\n;{}]*\)|[A-Za-z_$][\w$]*)\s*=>"
    )
    for match in arrows.finditer(masked):
        symbols.append(_symbol(
            path, source, masked, match,
            "async function" if match.group(2) else "function",
            match.group(1), detail=match.group(3),
        ))
    return symbols


def _go(path: str, source: str, masked: str) -> list[Symbol]:
    symbols: list[Symbol] = []
    types = re.compile(r"(?m)^[ \t]*type\s+([A-Za-z_]\w*)\s+(struct|interface)\b")
    for match in types.finditer(masked):
        symbols.append(_symbol(path, source, masked, match, match.group(2), match.group(1)))
    functions = re.compile(
        r"(?m)^[ \t]*func\s*(?:\(\s*[^)]*?\s+\*?([A-Za-z_]\w*)\s*\)\s*)?"
        r"([A-Za-z_]\w*)\s*(\([^\n{]*\)(?:\s*\([^\n{]*\)|\s+[^\s{]+)?)"
    )
    for match in functions.finditer(masked):
        owner, name, detail = match.groups()
        symbols.append(_symbol(
            path, source, masked, match, "method" if owner else "function",
            f"{owner}.{name}" if owner else name, detail=detail,
        ))
    return symbols


def _rust(path: str, source: str, masked: str) -> list[Symbol]:
    symbols: list[Symbol] = []
    types = re.compile(
        r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?\s+)?"
        r"(struct|enum|trait|union|type)\s+([A-Za-z_]\w*)"
    )
    for match in types.finditer(masked):
        kind, name = match.groups()
        symbols.append(_symbol(path, source, masked, match, kind, name, body=kind != "type"))
    # Record impl body ranges first so methods carry useful Type.method names.
    # This intentionally handles common inherent and `Trait for Type` impls,
    # without pretending to parse every Rust type expression.
    impls: list[tuple[int, int, str]] = []
    impl_re = re.compile(
        r"(?m)^[ \t]*(?:unsafe\s+)?impl(?:\s*<[^\n{]+?>)?\s+"
        r"(?:(?:[^\n{]+?)\s+for\s+)?(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)"
        r"(?:\s*<[^\n{]*>)?[^\n{]*\{"
    )
    for impl in impl_re.finditer(masked):
        opening = masked.find("{", impl.start(), impl.end())
        closing = _closing_brace(masked, opening)
        if closing is not None:
            impls.append((opening, closing, impl.group(1)))

    functions = re.compile(
        r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?\s+)?(?:(async)\s+)?"
        r"(?:const\s+)?(?:unsafe\s+)?(?:extern\s+[^\s]+\s+)?"
        r"fn\s+([A-Za-z_]\w*)\s*(?:<[^\n{;]+?>\s*)?"
        # Stop at the first closing parenthesis.  The previous greedy form
        # swallowed `)` from return types such as Result<(), Error>.
        r"(\((?:[^()\n{;]|\([^()\n{;]*\))*\)(?:\s*->\s*[^\n{]+)?)"
    )
    for match in functions.finditer(masked):
        owner = next(
            (name for opening, closing, name in impls if opening < match.start() < closing),
            None,
        )
        name = f"{owner}.{match.group(2)}" if owner else match.group(2)
        symbols.append(_symbol(
            path, source, masked, match,
            "method" if owner else ("async function" if match.group(1) else "function"),
            name, detail=match.group(3),
        ))
    return symbols


def polyglot_symbols(workspace: Workspace, path: str) -> tuple[list[Symbol], str | None]:
    """Map one supported non-Python source file without executing it."""
    suffix = PurePosixPath(path).suffix.lower()
    try:
        source = workspace.read_bytes(path, max_bytes=MAX_SOURCE_BYTES).decode("utf-8-sig")
    except WorkspaceError as error:
        return [], f"{path}: {error}"
    except UnicodeDecodeError as error:
        return [], f"{path}: cannot decode UTF-8 source ({error})"
    masked = _mask(source)
    module = Symbol(
        path, 1, max(1, source.count("\n") + 1), "module", PurePosixPath(path).stem
    )
    if suffix in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}:
        found = _javascript(path, source, masked)
    elif suffix == ".go":
        found = _go(path, source, masked)
    elif suffix == ".rs":
        found = _rust(path, source, masked)
    else:
        return [], None
    return [module, *sorted(found, key=lambda item: (item.line, item.qualified_name))], None
