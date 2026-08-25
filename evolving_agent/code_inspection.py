"""Compact, AST-backed navigation for Python source trees.

Reading whole modules is wasteful when the first question is usually "where is the
relevant code?"  This module produces a source map with real line ranges and can
then retrieve one definition by qualified name.  It uses Python's own parser, so
multiline signatures, decorators, async functions, and nested classes do not
confuse text heuristics.
"""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable

_MAX_FILE_BYTES = 2_000_000
_MAX_TREE_FILES = 80
_MAX_TREE_BYTES = 6_000_000
_MAX_OUTPUT = 14_000


class CodeInspectionError(Exception):
    """Python source could not be mapped as requested."""


@dataclass(frozen=True)
class PythonSource:
    """One parsed Python file and its decoded source."""

    path: str
    text: str
    tree: ast.Module


def parse_python(path: str, data: bytes) -> PythonSource:
    """Decode and parse one bounded Python source file."""
    if len(data) > _MAX_FILE_BYTES:
        raise CodeInspectionError(
            f"{path!r} is too large to inspect ({len(data)} bytes; limit {_MAX_FILE_BYTES})."
        )
    try:
        # Honor PEP 263 encoding cookies exactly as the Python tokenizer does,
        # so line ranges and excerpts correspond to what the interpreter sees.
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        text = data.decode(encoding)
    except (LookupError, SyntaxError, UnicodeDecodeError) as error:
        raise CodeInspectionError(f"{path!r} has an invalid source encoding: {error}.") from error
    try:
        tree = ast.parse(text, filename=path, type_comments=True)
    except SyntaxError as error:
        location = f"line {error.lineno}" if error.lineno else "an unknown line"
        raise CodeInspectionError(f"{path!r} is not valid Python ({location}: {error.msg}).") from error
    return PythonSource(path, text, tree)


def outline(source: PythonSource) -> str:
    """Return a compact structural map of a parsed module."""
    lines = [f"## {source.path} ({len(source.text.splitlines())} lines)"]
    imports = _imports(source.tree.body)
    if imports:
        lines.append("imports: " + ", ".join(imports))
    public_nodes = [
        node for node in source.tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not public_nodes:
        lines.append("(no top-level classes or functions)")
    for node in public_nodes:
        _append_node(lines, node, "", depth=0)
    return "\n".join(lines)


def definition(source: PythonSource, qualified_name: str) -> str:
    """Return one exact class/function definition with line-number metadata."""
    parts = qualified_name.split(".")
    if not qualified_name.strip() or any(not part for part in parts):
        raise CodeInspectionError("'symbol' must be a dotted name such as 'Session.run'.")
    body: Iterable[ast.stmt] = source.tree.body
    found: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for part in parts:
        candidates = [
            node for node in body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == part
        ]
        if not candidates:
            raise CodeInspectionError(
                f"No definition named {qualified_name!r} exists in {source.path!r}. "
                "Call without 'symbol' to see the available qualified names."
            )
        found = candidates[0]
        body = found.body
    assert found is not None
    # Include decorators, which often materially alter behavior.
    first = min([found.lineno, *(item.lineno for item in found.decorator_list)])
    last = found.end_lineno or found.lineno
    lines = source.text.splitlines()
    excerpt = "\n".join(lines[first - 1:last])
    heading = f"[{source.path}:{first}-{last}] {qualified_name}\n"
    return _bounded(heading + excerpt)


def tree_outline(
    sources: Iterable[PythonSource],
    *,
    omitted: int = 0,
    errors: Iterable[str] = (),
) -> str:
    """Combine file maps and nonfatal parse warnings under one output bound."""
    rendered = "\n\n".join(outline(source) for source in sources)
    warnings = list(errors)
    if warnings:
        rendered += "\n\nParse warnings:\n" + "\n".join(f"- {item}" for item in warnings[:20])
        if len(warnings) > 20:
            rendered += f"\n- ... [{len(warnings) - 20} more warnings]"
    if omitted:
        rendered += f"\n\n... [{omitted} additional Python files omitted; narrow 'path']"
    return _bounded(rendered or "No Python files found under that path.")


def tree_limits() -> tuple[int, int]:
    """Return the file-count and aggregate-byte bounds for directory mapping."""
    return _MAX_TREE_FILES, _MAX_TREE_BYTES


def _append_node(
    lines: list[str],
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    parent: str,
    *,
    depth: int,
) -> None:
    qualified = f"{parent}.{node.name}" if parent else node.name
    indent = "  " * depth
    end = node.end_lineno or node.lineno
    if isinstance(node, ast.ClassDef):
        bases = ""
        if node.bases:
            bases = "(" + ", ".join(_safe_unparse(base) for base in node.bases) + ")"
        label = f"class {qualified}{bases}"
    else:
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        signature = _safe_unparse(node.args)
        returns = f" -> {_safe_unparse(node.returns)}" if node.returns is not None else ""
        label = f"{prefix} {qualified}({signature}){returns}"
    doc = ast.get_docstring(node, clean=True)
    summary = f" — {doc.splitlines()[0][:160]}" if doc else ""
    lines.append(f"{indent}{label}  [L{node.lineno}-{end}]{summary}")
    if isinstance(node, ast.ClassDef):
        for child in node.body:
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                _append_node(lines, child, qualified, depth=depth + 1)


def _imports(body: list[ast.stmt]) -> list[str]:
    names: list[str] = []
    for node in body:
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            names.append(prefix + ".{" + ",".join(alias.name for alias in node.names) + "}")
    return names[:30] + (["…"] if len(names) > 30 else [])


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node).replace("\n", " ")
    except (ValueError, RecursionError):
        return "…"


def _bounded(text: str) -> str:
    if len(text) <= _MAX_OUTPUT:
        return text
    keep = _MAX_OUTPUT - 80
    return text[:keep] + f"\n... [output truncated at {_MAX_OUTPUT} characters; narrow path or symbol]"


def is_python_path(path: str) -> bool:
    """Recognize source files by their portable suffix."""
    return PurePosixPath(path).suffix.lower() in {".py", ".pyi"}
