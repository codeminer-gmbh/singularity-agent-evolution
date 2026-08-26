import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class ListFilesToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "docs" / "nested").mkdir(parents=True)
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        (self.root / "root.py").write_text("print('root')", encoding="utf-8")
        (self.root / "docs" / "guide.txt").write_text("guide", encoding="utf-8")
        (self.root / "docs" / "module.py").write_text("x = 1", encoding="utf-8")
        (self.root / "docs" / "nested" / "deep.py").write_text(
            "deep = True", encoding="utf-8"
        )
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_default_listing_remains_recursive_and_reports_completion(self) -> None:
        result = self.tools.call("list_files", {})

        self.assertIn("a.txt (1 bytes)", result)
        self.assertIn("docs/nested/deep.py (11 bytes)", result)
        self.assertTrue(result.endswith("[showing results 1-5; end of results]"))

    def test_directory_scope_recursion_and_direct_file_scope(self) -> None:
        shallow = self.tools.call(
            "list_files", {"path": "docs", "recursive": False}
        )
        self.assertIn("docs/guide.txt", shallow)
        self.assertIn("docs/module.py", shallow)
        self.assertNotIn("deep.py", shallow)

        direct = self.tools.call("list_files", {"path": "root.py"})
        self.assertEqual(
            direct,
            "root.py (13 bytes)\n[showing results 1-1; end of results]",
        )

    def test_pattern_and_pagination_compose_without_duplicates(self) -> None:
        first = self.tools.call(
            "list_files", {"pattern": "*.py", "max_results": 2}
        )
        self.assertIn("next_start=3", first)

        second = self.tools.call(
            "list_files", {"pattern": "*.py", "max_results": 2, "start": 3}
        )
        listed = {
            line.rsplit(" (", 1)[0]
            for line in (first + "\n" + second).splitlines()
            if not line.startswith("[")
        }
        self.assertEqual(
            listed, {"root.py", "docs/module.py", "docs/nested/deep.py"}
        )
        self.assertTrue(second.endswith("[showing results 3-3; end of results]"))

    def test_invalid_scope_and_arguments_are_actionable(self) -> None:
        with self.assertRaisesRegex(ToolFailureError, "does not exist"):
            self.tools.call("list_files", {"path": "missing"})
        with self.assertRaisesRegex(ToolFailureError, "must not be blank"):
            self.tools.call("list_files", {"pattern": " "})
        with self.assertRaisesRegex(ToolFailureError, "no greater than 500"):
            self.tools.call("list_files", {"max_results": 501})

    def test_definition_publishes_navigation_controls(self) -> None:
        definition = next(
            definition
            for definition in self.tools.definitions()
            if definition.name == "list_files"
        )
        properties = definition.input_schema["properties"]
        self.assertEqual(
            set(properties), {"path", "recursive", "pattern", "start", "max_results"}
        )
        self.assertEqual(properties["max_results"]["maximum"], 500)


if __name__ == "__main__":
    unittest.main()
