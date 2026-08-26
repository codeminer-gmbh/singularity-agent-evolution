import tempfile
import unittest
from pathlib import Path

from evolving_agent.code_outline import OutlineError, outline_python
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class PythonOutlineTests(unittest.TestCase):
    def test_reports_signatures_constants_docs_and_nested_definitions(self):
        source = '''"""A useful module.\nMore details."""
import os
LIMIT: int = 4

class Worker(Base, mode="safe"):
    """Does work."""
    label = "x"

    async def run(self, item: str = "a") -> bool:
        """Run one item."""
        def finish(code: int = 0):
            return code
        return True
'''
        result = outline_python(source, "worker.py")
        self.assertIn("# A useful module.", result)
        self.assertIn("import os", result)
        self.assertIn("LIMIT: int = 4", result)
        self.assertIn("class Worker(Base, mode='safe'):", result)
        self.assertIn("async def run(self, item: str='a') -> bool", result)
        self.assertIn("def finish(code: int=0)", result)
        self.assertNotIn("return True", result)

    def test_syntax_error_is_actionable(self):
        with self.assertRaisesRegex(OutlineError, "line 1"):
            outline_python("def broken(: pass", "bad.py")

    def test_giant_values_and_output_are_bounded(self):
        source = "\n".join(f"VALUE_{i} = {'x' * 500!r}" for i in range(500))
        result = outline_python(source, "large.py")
        self.assertLessEqual(len(result), 30_030)
        self.assertIn("[outline truncated]", result)


class NavigationToolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        self.workspace.prepare()
        self.tools = WorkspaceTools(self.workspace, object())  # commands unused

    def tearDown(self):
        self.temporary.cleanup()

    def test_find_files_searches_beyond_preview_and_honors_scope(self):
        (self.root / "src" / "deep").mkdir(parents=True)
        (self.root / "src" / "one.py").write_text("x = 1")
        (self.root / "src" / "deep" / "two.py").write_text("x = 2")
        (self.root / "other.txt").write_text("no")
        result = self.tools.call(
            "find_files", {"pattern": "*.py", "path": "src", "max_results": 1}
        )
        self.assertIn("src/one.py", result)
        self.assertIn("1 more matches omitted; 2 total", result)
        self.assertNotIn("other.txt", result)

    def test_find_files_rejects_missing_scope_and_invalid_limit(self):
        with self.assertRaisesRegex(ToolFailureError, "not a file or directory"):
            self.tools.call("find_files", {"pattern": "*", "path": "missing"})
        with self.assertRaises(ToolFailureError):
            self.tools.call("find_files", {"pattern": "*", "max_results": 0})

    def test_outline_python_tool_reads_workspace_file(self):
        (self.root / "sample.py").write_text("def answer(x: int) -> int:\n    return x\n")
        result = self.tools.call("outline_python", {"path": "sample.py"})
        self.assertIn("def answer(x: int) -> int", result)

    def test_outline_tool_wraps_parse_and_binary_failures(self):
        (self.root / "bad.py").write_text("def nope(")
        with self.assertRaisesRegex(ToolFailureError, "Cannot parse"):
            self.tools.call("outline_python", {"path": "bad.py"})
        (self.root / "binary.py").write_bytes(b"\xff")
        with self.assertRaisesRegex(ToolFailureError, "not UTF-8"):
            self.tools.call("outline_python", {"path": "binary.py"})


if __name__ == "__main__":
    unittest.main()
