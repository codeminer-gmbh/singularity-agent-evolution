"""Compact, deterministic structural outlines for Python source files.

This deliberately uses the standard-library AST rather than regexes or importing the
file.  Consequently inspection never executes project code and still understands
multiline signatures, decorators, async functions, and nested definitions.
"""

from __future__ import annotations

import ast

_MAX_OUTPUT_CHARACTERS = 30_000
_MAX_FRAGMENT_CHARACTERS = 240


class OutlineError(Exception):
    """The requested source cannot be represented as a Python outline."""


def _fragment(node: ast.AST) -> str:
    """Render one expression compactly and keep hostile giant literals bounded."""
    try:
        text = ast.unparse(node)
    except (ValueError, RecursionError):
        text = "..."
    text = " ".join(text.split())
    if len(text) > _MAX_FRAGMENT_CHARACTERS:
        return text[: _MAX_FRAGMENT_CHARACTERS - 3] + "..."
    return text


def _location(node: ast.AST) -> str:
    start = getattr(node, "lineno", "?")
    end = getattr(node, "end_lineno", start)
    return str(start) if end == start else f"{start}-{end}"


def _doc(node: ast.AST) -> str | None:
    value = ast.get_docstring(node, clean=True)
    if not value:
        return None
    first = " ".join(value.splitlines()[0].split())
    if len(first) > 160:
        first = first[:157] + "..."
    return first


def _arguments(arguments: ast.arguments) -> str:
    """Use an artificial function to let ast.unparse format all argument forms."""
    probe = ast.FunctionDef(
        name="_", args=arguments, body=[ast.Pass()], decorator_list=[]
    )
    rendered = ast.unparse(ast.fix_missing_locations(probe))
    return rendered[rendered.find("(") : rendered.find("):") + 1]


class _Outline(ast.NodeVisitor):
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.depth = 0

    def add(self, node: ast.AST, text: str) -> None:
        self.lines.append(f"{_location(node):>9}  {'  ' * self.depth}{text}")

    def _documented(self, node: ast.AST) -> None:
        value = _doc(node)
        if value:
            self.lines.append(f"{'':>9}  {'  ' * (self.depth + 1)}# {value}")

    def visit_Import(self, node: ast.Import) -> None:
        self.add(node, _fragment(node))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.add(node, _fragment(node))

    def visit_Assign(self, node: ast.Assign) -> None:
        # Outlines identify simple module/class configuration without reproducing
        # potentially huge data values. Local implementation assignments are noise.
        if self.depth <= 1 and all(isinstance(target, ast.Name) for target in node.targets):
            names = ", ".join(target.id for target in node.targets)
            self.add(node, f"{names} = {_fragment(node.value)}")

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self.depth <= 1 and isinstance(node.target, ast.Name):
            value = f" = {_fragment(node.value)}" if node.value is not None else ""
            self.add(node, f"{node.target.id}: {_fragment(node.annotation)}{value}")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.add(decorator, f"@{_fragment(decorator)}")
        bases = [_fragment(base) for base in node.bases]
        bases.extend(
            f"{keyword.arg}={_fragment(keyword.value)}" for keyword in node.keywords
        )
        suffix = f"({', '.join(bases)})" if bases else ""
        self.add(node, f"class {node.name}{suffix}:")
        self._documented(node)
        self.depth += 1
        for child in node.body:
            self.visit(child)
        self.depth -= 1

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str) -> None:
        for decorator in node.decorator_list:
            self.add(decorator, f"@{_fragment(decorator)}")
        returns = f" -> {_fragment(node.returns)}" if node.returns is not None else ""
        self.add(node, f"{prefix} {node.name}{_arguments(node.args)}{returns}:")
        self._documented(node)
        self.depth += 1
        # Recurse to expose genuinely nested definitions and their dependencies,
        # but ordinary statements produce no output.
        for child in node.body:
            self.visit(child)
        self.depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function(node, "def")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function(node, "async def")


def outline_python(source: str, path: str = "<source>") -> str:
    """Return a bounded line-numbered structural map of *source*.

    Raises:
        OutlineError: If parsing fails or Python's parser cannot handle the input.
    """
    try:
        tree = ast.parse(source, filename=path, type_comments=True)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as invalid:
        if isinstance(invalid, SyntaxError):
            where = f"line {invalid.lineno}, column {invalid.offset}"
            message = invalid.msg
        else:
            where = "the supplied source"
            message = str(invalid)
        raise OutlineError(f"Cannot parse {path!r} at {where}: {message}.") from invalid

    visitor = _Outline()
    module_doc = _doc(tree)
    if module_doc:
        visitor.lines.append(f"{'':>9}  # {module_doc}")
    visitor.visit(tree)
    heading = f"Python outline for {path} ({len(source.splitlines())} lines)\n"
    body = "\n".join(visitor.lines) if visitor.lines else "(no declarations found)"
    result = heading + body
    if len(result) > _MAX_OUTPUT_CHARACTERS:
        result = result[:_MAX_OUTPUT_CHARACTERS] + "\n... [outline truncated]"
    return result
