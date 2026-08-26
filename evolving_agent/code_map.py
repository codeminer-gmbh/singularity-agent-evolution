"""Bounded structural maps of Python source trees.

Literal search answers "where is this text?" but is a poor way to learn an
unfamiliar repository.  This module parses source without importing or running
it and emits the classes, functions, methods, constants, signatures, and short
documentation that form its public shape.
"""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass
from pathlib import PurePosixPath

from evolving_agent.workspace import Workspace, WorkspaceError

_MAX_SOURCE_BYTES = 2_000_000
_MAX_SIGNATURE = 320
_MAX_DOC = 240


@dataclass(frozen=True)
class Symbol:
    path: str
    line: int
    end_line: int
    kind: str
    qualified_name: str
    detail: str = ""
    documentation: str = ""

    def render(self) -> str:
        location = f"{self.path}:{self.line}"
        if self.end_line > self.line:
            location += f"-{self.end_line}"
        text = f"{location}: {self.kind} {self.qualified_name}{self.detail}"
        if self.documentation:
            text += f" — {self.documentation}"
        return text


def _one_line(text: str | None, limit: int) -> str:
    if not text:
        return ""
    collapsed = " ".join(text.strip().split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def _unparse(node: ast.AST, prefix: str = "") -> str:
    try:
        rendered = prefix + ast.unparse(node)
    except (TypeError, ValueError):
        return ""
    return _one_line(rendered, _MAX_SIGNATURE)


def _decorators(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    values = [_unparse(item, "@") for item in node.decorator_list]
    values = [value for value in values if value]
    return (" ".join(values) + " ") if values else ""


def _class_detail(node: ast.ClassDef) -> str:
    arguments = [ast.unparse(item) for item in node.bases]
    arguments.extend(
        f"{item.arg}={ast.unparse(item.value)}" for item in node.keywords
    )
    suffix = f"({', '.join(arguments)})" if arguments else ""
    decorators = _decorators(node).strip()
    if decorators:
        suffix += f" [decorators: {decorators}]"
    return _one_line(suffix, _MAX_SIGNATURE)


def _function_detail(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    signature = f"({ast.unparse(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    decorators = _decorators(node).strip()
    if decorators:
        signature += f" [decorators: {decorators}]"
    return _one_line(signature, _MAX_SIGNATURE)


def _symbols_in_body(
    body: list[ast.stmt], path: str, prefix: str = ""
) -> list[Symbol]:
    symbols: list[Symbol] = []
    for node in body:
        if isinstance(node, ast.ClassDef):
            name = prefix + node.name
            symbols.append(
                Symbol(
                    path, node.lineno, node.end_lineno or node.lineno, "class", name,
                    _class_detail(node), _one_line(ast.get_docstring(node), _MAX_DOC),
                )
            )
            symbols.extend(_symbols_in_body(node.body, path, name + "."))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if prefix:
                kind = "async method" if isinstance(node, ast.AsyncFunctionDef) else "method"
            else:
                kind = (
                    "async function" if isinstance(node, ast.AsyncFunctionDef) else "function"
                )
            symbols.append(
                Symbol(
                    path, node.lineno, node.end_lineno or node.lineno, kind,
                    prefix + node.name, _function_detail(node),
                    _one_line(ast.get_docstring(node), _MAX_DOC),
                )
            )
        elif not prefix and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    annotation = ""
                    if isinstance(node, ast.AnnAssign) and node.annotation is not None:
                        annotation = ": " + _unparse(node.annotation)
                    symbols.append(
                        Symbol(path, node.lineno, node.end_lineno or node.lineno,
                               "constant", target.id, annotation)
                    )
    return symbols


def python_symbols(workspace: Workspace, path: str) -> tuple[list[Symbol], str | None]:
    """Parse one Python file, returning symbols or a readable syntax error."""
    try:
        data = workspace.read_bytes(path, max_bytes=_MAX_SOURCE_BYTES)
    except WorkspaceError as error:
        return [], f"{path}: {error}"
    # Match Python's own source decoding rules, including UTF-8 BOMs and valid
    # PEP 263 encoding cookies.  Importing the module just to discover its
    # encoding would execute arbitrary workspace code.
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        source = data.decode(encoding)
    except (LookupError, SyntaxError, UnicodeDecodeError) as error:
        return [], f"{path}: cannot decode Python source ({error})"
    try:
        tree = ast.parse(source, filename=path, type_comments=True)
    except (SyntaxError, ValueError, RecursionError) as error:
        line = getattr(error, "lineno", None) or 1
        message = getattr(error, "msg", None) or str(error)
        return [], f"{path}:{line}: syntax error: {message}"
    try:
        documentation = _one_line(ast.get_docstring(tree), _MAX_DOC)
        # Emit a module record even when it has no docstring.  Otherwise empty
        # modules, package markers, and declarative files silently disappear.
        symbols = [
            Symbol(
                path,
                1,
                max(1, getattr(tree, "end_lineno", 1) or 1),
                "module",
                PurePosixPath(path).stem,
                documentation=documentation,
            )
        ]
        symbols.extend(_symbols_in_body(tree.body, path))
    except (TypeError, ValueError, RecursionError) as error:
        return [], f"{path}: cannot render structure ({error})"
    return symbols, None


def iter_source_paths(workspace: Workspace, path: str, pattern: str | None):
    """Yield stable Python, JS/TS, Go, and Rust paths in a scope."""
    # Imported lazily to keep polyglot_map free to reuse the Symbol renderer
    # without an import cycle while this module is being initialized.
    from .polyglot_map import SOURCE_SUFFIXES

    suffixes = SOURCE_SUFFIXES | {".py"}
    for entry in workspace.matching_entries(path, recursive=True, pattern=pattern):
        if PurePosixPath(entry.relative_path).suffix.lower() in suffixes:
            yield entry.relative_path


def source_symbols(workspace: Workspace, path: str) -> tuple[list[Symbol], str | None]:
    """Map one supported source file without importing or executing it."""
    if PurePosixPath(path).suffix.lower() == ".py":
        return python_symbols(workspace, path)
    from .polyglot_map import polyglot_symbols

    return polyglot_symbols(workspace, path)


def iter_python_paths(workspace: Workspace, path: str, pattern: str | None):
    """Yield stable Python paths (compatibility helper for existing callers)."""
    for source_path in iter_source_paths(workspace, path, pattern):
        if source_path.endswith(".py"):
            yield source_path
