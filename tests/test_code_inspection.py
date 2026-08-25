from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evolving_agent.code_inspection import CodeInspectionError, definition, outline, parse_python
from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


SOURCE = '''"""Example module."""
import os
from collections import defaultdict


def traced(function):
    return function


class Worker(Base):
    """Runs one unit of work."""

    @traced
    async def run(self, value: int = 3) -> str:
        """Run the value."""
        return str(value)


def helper(name: str, *, loud: bool = False):
    return name.upper() if loud else name
'''


class PythonInspectionUnitTests(unittest.TestCase):
    def test_outline_has_qualified_symbols_signatures_and_ranges(self) -> None:
        source = parse_python("sample.py", SOURCE.encode())
        result = outline(source)
        self.assertIn("imports: os, collections.{defaultdict}", result)
        self.assertIn("class Worker(Base)", result)
        self.assertIn("async def Worker.run(self, value: int=3) -> str", result)
        self.assertIn("Runs one unit of work.", result)
        self.assertRegex(result, r"Worker\.run.*\[L14-16\]")
        self.assertIn("def helper(name: str, *, loud: bool=False)", result)

    def test_definition_includes_decorator_and_exact_location(self) -> None:
        result = definition(parse_python("sample.py", SOURCE.encode()), "Worker.run")
        self.assertTrue(result.startswith("[sample.py:13-16] Worker.run\n    @traced"))
        self.assertIn("async def run", result)
        self.assertNotIn("def helper", result)

    def test_missing_symbol_is_actionable(self) -> None:
        with self.assertRaisesRegex(CodeInspectionError, "Call without 'symbol'"):
            definition(parse_python("sample.py", SOURCE.encode()), "Worker.missing")

    def test_pep263_source_encoding_is_honored(self) -> None:
        data = "# coding: latin-1\ndef café():\n    pass\n".encode("latin-1")
        self.assertIn("café", outline(parse_python("legacy.py", data)))


class PythonInspectionToolTests(unittest.TestCase):
    def make_tools(self, root: Path) -> WorkspaceTools:
        return WorkspaceTools(Workspace(root), CommandRunner(root))

    def test_tool_is_published_and_retrieves_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.py").write_text(SOURCE)
            tools = self.make_tools(root)
            item = next(item for item in tools.definitions() if item.name == "inspect_python")
            self.assertEqual(["path"], item.input_schema["required"])
            result = tools.call("inspect_python", {"path": "sample.py", "symbol": "Worker.run"})
            self.assertIn("[sample.py:13-16]", result)

    def test_directory_map_is_recursive_scoped_and_tolerates_bad_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pkg").mkdir()
            (root / "pkg" / "nested").mkdir()
            (root / "pkg" / "good.py").write_text("def useful(x: int):\n    return x\n")
            (root / "pkg" / "nested" / "bad.py").write_text("def broken(:\n")
            (root / "outside.py").write_text("def outside(): pass\n")
            result = self.make_tools(root).call("inspect_python", {"path": "pkg"})
            self.assertIn("## pkg/good.py", result)
            self.assertIn("def useful(x: int)", result)
            self.assertIn("Parse warnings:", result)
            self.assertIn("pkg/nested/bad.py", result)
            self.assertNotIn("outside", result)

    def test_symbol_is_rejected_for_directory_and_non_python_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "note.txt").write_text("hello")
            tools = self.make_tools(root)
            with self.assertRaisesRegex(ToolFailureError, "not a .py"):
                tools.call("inspect_python", {"path": "note.txt"})
            with self.assertRaisesRegex(ToolFailureError, "only be used"):
                tools.call("inspect_python", {"path": ".", "symbol": "Thing"})


if __name__ == "__main__":
    unittest.main()
