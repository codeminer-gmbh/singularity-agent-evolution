"""Bounded structural maps of source trees without importing or executing code.

Python uses its real AST.  Other common languages use deliberately conservative,
line-oriented declaration recognizers.  The latter are not parsers, but they give
an agent a useful first map of polyglot repositories without requiring compilers
or language-server dependencies in the runtime image.
"""

from __future__ import annotations

import ast
import io
import re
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
    arguments.extend(f"{item.arg}={ast.unparse(item.value)}" for item in node.keywords)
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


def _symbols_in_body(body: list[ast.stmt], path: str, prefix: str = "") -> list[Symbol]:
    symbols: list[Symbol] = []
    for node in body:
        if isinstance(node, ast.ClassDef):
            name = prefix + node.name
            symbols.append(Symbol(path, node.lineno, node.end_lineno or node.lineno,
                                  "class", name, _class_detail(node),
                                  _one_line(ast.get_docstring(node), _MAX_DOC)))
            symbols.extend(_symbols_in_body(node.body, path, name + "."))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if prefix:
                kind = "async method" if isinstance(node, ast.AsyncFunctionDef) else "method"
            else:
                kind = "async function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            symbols.append(Symbol(path, node.lineno, node.end_lineno or node.lineno, kind,
                                  prefix + node.name, _function_detail(node),
                                  _one_line(ast.get_docstring(node), _MAX_DOC)))
        elif not prefix and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    annotation = ""
                    if isinstance(node, ast.AnnAssign) and node.annotation is not None:
                        annotation = ": " + _unparse(node.annotation)
                    symbols.append(Symbol(path, node.lineno, node.end_lineno or node.lineno,
                                          "constant", target.id, annotation))
    return symbols


def python_symbols(workspace: Workspace, path: str) -> tuple[list[Symbol], str | None]:
    """Parse one Python file, returning symbols or a readable syntax error."""
    try:
        data = workspace.read_bytes(path, max_bytes=_MAX_SOURCE_BYTES)
    except WorkspaceError as error:
        return [], f"{path}: {error}"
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
        symbols = [Symbol(path, 1, max(1, getattr(tree, "end_lineno", 1) or 1),
                          "module", PurePosixPath(path).stem,
                          documentation=documentation)]
        symbols.extend(_symbols_in_body(tree.body, path))
    except (TypeError, ValueError, RecursionError) as error:
        return [], f"{path}: cannot render structure ({error})"
    return symbols, None


# A small, dependency-free polyglot map. Patterns are anchored and intentionally
# prefer false negatives over reporting calls and control flow as declarations.
_SOURCE_FAMILIES = {
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "javascript", ".tsx": "javascript",
    ".go": "go", ".rs": "rust", ".java": "jvm", ".kt": "jvm",
    ".kts": "jvm", ".scala": "jvm", ".cs": "c", ".c": "c",
    ".h": "c", ".cc": "c", ".cpp": "c", ".cxx": "c", ".hpp": "c",
    ".rb": "ruby", ".sh": "shell", ".bash": "shell", ".zsh": "shell",
}
_SUPPORTED_SUFFIXES = frozenset((*_SOURCE_FAMILIES, ".py", ".pyi"))

# Each tuple is (kind, expression). Every expression exposes a ``name`` group.
_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "javascript": (
        ("class", re.compile(r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?class\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("interface", re.compile(r"^(?:export\s+)?(?:declare\s+)?interface\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("enum", re.compile(r"^(?:export\s+)?(?:declare\s+)?(?:const\s+)?enum\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("type", re.compile(r"^(?:export\s+)?(?:declare\s+)?type\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("namespace", re.compile(r"^(?:export\s+)?(?:declare\s+)?(?:namespace|module)\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("function", re.compile(r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s*(?P<name>[A-Za-z_$][\w$]*)\s*\(")),
        ("function", re.compile(r"^(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>")),
    ),
    "go": (
        ("type", re.compile(r"^type\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("method", re.compile(r"^func\s*\([^)]*\)\s*(?P<name>[A-Za-z_]\w*)\s*(?:\[[^]]*\])?\s*\(")),
        ("function", re.compile(r"^func\s+(?P<name>[A-Za-z_]\w*)\s*(?:\[[^]]*\])?\s*\(")),
        ("constant", re.compile(r"^const\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("variable", re.compile(r"^var\s+(?P<name>[A-Za-z_]\w*)\b")),
    ),
    "rust": (
        ("macro", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?macro_rules!\s*(?P<name>[A-Za-z_]\w*)")),
        ("function", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+(?:\"[^\"]+\"\s+)?)?fn\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("struct", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?struct\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("enum", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?enum\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("trait", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("type", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?type\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("module", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("constant", re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+(?P<name>[A-Za-z_]\w*)\b")),
    ),
    "jvm": (
        ("class", re.compile(r"^(?:(?:public|private|protected|internal|abstract|final|sealed|open|data|static)\s+)*(?:class|object|record)\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("interface", re.compile(r"^(?:(?:public|private|protected|internal|sealed|functional)\s+)*(?:interface|trait)\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("enum", re.compile(r"^(?:(?:public|private|protected|internal)\s+)*enum(?:\s+class)?\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
        ("function", re.compile(r"^(?:(?:public|private|protected|internal|open|override|suspend|inline|operator|tailrec)\s+)*fun\s+(?:[\w.$<>?]+\.)?(?P<name>[A-Za-z_$][\w$]*)\s*\(")),
        ("function", re.compile(r"^(?:(?:public|private|protected|static|final|abstract|synchronized|native|default|strictfp)\s+)*(?:<[^>]+>\s+)?[\w.$<>?,\[\]]+\s+(?P<name>[A-Za-z_$][\w$]*)\s*\([^;{}]*\)\s*(?:throws\b|\{|;|$)")),
        ("function", re.compile(r"^(?:(?:private|protected|override|final|implicit|inline|transparent)\s+)*def\s+(?P<name>[A-Za-z_$][\w$]*)\b")),
    ),
    "c": (
        ("type", re.compile(r"^(?:typedef\s+)?(?:struct|union|enum|class|interface)\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("function", re.compile(r"^(?:(?:public|private|protected|internal|static|extern|inline|virtual|constexpr|consteval|friend|async|unsafe)\s+)*(?:[\w:*&<>?,\[\].]+\s+)+(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:\{|$)")),
    ),
    "ruby": (
        ("class", re.compile(r"^class\s+(?P<name>[A-Z]\w*(?:::\w+)*)\b")),
        ("module", re.compile(r"^module\s+(?P<name>[A-Z]\w*(?:::\w+)*)\b")),
        ("function", re.compile(r"^def\s+(?:self\.)?(?P<name>[A-Za-z_]\w*[!?=]?)\b")),
        ("constant", re.compile(r"^(?P<name>[A-Z][A-Z0-9_]*)\s*=")),
    ),
    "shell": (
        ("function", re.compile(r"^(?:function\s+)?(?P<name>[A-Za-z_]\w*)\s*\(\s*\)\s*\{")),
        ("function", re.compile(r"^function\s+(?P<name>[A-Za-z_]\w*)\b")),
        ("constant", re.compile(r"^(?:(?:export|readonly)\s+)?(?P<name>[A-Z][A-Z0-9_]*)\s*=")),
    ),
}


def _decode_source(workspace: Workspace, path: str) -> tuple[str | None, str | None]:
    try:
        data = workspace.read_bytes(path, max_bytes=_MAX_SOURCE_BYTES)
    except WorkspaceError as error:
        return None, f"{path}: {error}"
    try:
        return data.decode("utf-8-sig"), None
    except UnicodeDecodeError as error:
        return None, f"{path}: cannot decode source as UTF-8 ({error})"


def _strip_comments(line: str, family: str, in_block: bool) -> tuple[str, bool]:
    """Mask comments and strings enough to keep recognizers declaration-only."""
    if family in {"ruby", "shell"}:
        marker = line.find("#")
        return (line if marker < 0 else line[:marker]), False
    output: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(line):
        char = line[index]
        pair = line[index:index + 2]
        if in_block:
            if pair == "*/":
                in_block = False
                index += 2
            else:
                index += 1
            output.append(" ")
        elif quote:
            output.append(" ")
            if char == "\\":
                index += 2
                output.append(" ")
            else:
                if char == quote:
                    quote = None
                index += 1
        elif pair == "/*":
            in_block = True
            output.append(" ")
            index += 2
        elif pair == "//":
            break
        elif char in {'"', "'", "`"}:
            quote = char
            output.append(" ")
            index += 1
        else:
            output.append(char)
            index += 1
    return "".join(output), in_block


def polyglot_symbols(workspace: Workspace, path: str) -> tuple[list[Symbol], str | None]:
    """Recognize declarations in one supported non-Python source file."""
    suffix = PurePosixPath(path).suffix.lower()
    family = _SOURCE_FAMILIES.get(suffix)
    if family is None:
        return [], None
    source, error = _decode_source(workspace, path)
    if error or source is None:
        return [], error
    symbols = [Symbol(path, 1, max(1, source.count("\n") + 1), "module",
                      PurePosixPath(path).stem, f" [{family}]")]
    in_block = False
    for number, original in enumerate(source.splitlines(), 1):
        clean, in_block = _strip_comments(original, family, in_block)
        candidate = clean.strip()
        if not candidate or candidate.startswith(("@", "#", "[")):
            continue
        for kind, expression in _PATTERNS[family]:
            match = expression.match(candidate)
            if match:
                name = match.group("name")
                if name in {"if", "for", "while", "switch", "catch", "return", "new", "sizeof"}:
                    continue
                # The declaration itself is more useful than a second invented
                # signature grammar, and remains compact through _one_line.
                declaration = _one_line(original.strip(), _MAX_SIGNATURE)
                detail = f" — {declaration}" if declaration and declaration != name else ""
                symbols.append(Symbol(path, number, number, kind, name, detail))
                break
    return symbols, None


def source_symbols(workspace: Workspace, path: str) -> tuple[list[Symbol], str | None]:
    """Map a supported source file with the best available recognizer."""
    if PurePosixPath(path).suffix.lower() in {".py", ".pyi"}:
        return python_symbols(workspace, path)
    return polyglot_symbols(workspace, path)


def iter_source_paths(workspace: Workspace, path: str, pattern: str | None):
    """Yield stable supported source paths under a file or directory scope."""
    for entry in workspace.matching_entries(path, recursive=True, pattern=pattern):
        if PurePosixPath(entry.relative_path).suffix.lower() in _SUPPORTED_SUFFIXES:
            yield entry.relative_path


# Compatibility for callers from older iterations.
def iter_python_paths(workspace: Workspace, path: str, pattern: str | None):
    for source_path in iter_source_paths(workspace, path, pattern):
        if PurePosixPath(source_path).suffix.lower() in {".py", ".pyi"}:
            yield source_path
