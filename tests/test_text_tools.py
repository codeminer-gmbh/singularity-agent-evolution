import stat
import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace, WorkspaceError


class TextToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.workspace = Workspace(root)
        self.workspace.prepare()
        self.tools = WorkspaceTools(self.workspace, CommandRunner(root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_search_finds_lines_with_pattern_and_case_control(self) -> None:
        self.workspace.write_text("src/one.py", "Alpha\nneedle here\nNEEDLE too\n")
        self.workspace.write_text("notes.txt", "needle elsewhere\n")

        result = self.tools.call(
            "search_files",
            {
                "query": "needle",
                "path_pattern": "src/*.py",
                "case_sensitive": False,
            },
        )

        self.assertEqual(
            result,
            "src/one.py:2: needle here\nsrc/one.py:3: NEEDLE too",
        )

    def test_search_has_strict_bounded_arguments(self) -> None:
        with self.assertRaisesRegex(ToolFailureError, "between 1 and 200"):
            self.tools.call("search_files", {"query": "x", "max_results": 201})
        with self.assertRaisesRegex(ToolFailureError, "true or false"):
            self.tools.call("search_files", {"query": "x", "case_sensitive": 1})

    def test_edit_replaces_unique_excerpt_and_preserves_mode(self) -> None:
        path = self.workspace.root / "script.py"
        self.workspace.write_text("script.py", "before\nold value\nafter\n")
        path.chmod(0o754)

        result = self.tools.call(
            "edit_file",
            {"path": "script.py", "old_text": "old value", "new_text": "new value"},
        )

        self.assertIn("1 replacement", result)
        self.assertEqual(path.read_text(), "before\nnew value\nafter\n")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o754)

    def test_edit_refuses_ambiguous_or_stale_excerpt_without_writing(self) -> None:
        original = "same\nsame\n"
        self.workspace.write_text("repeated.txt", original)

        with self.assertRaisesRegex(ToolFailureError, "occurs 2 times"):
            self.tools.call(
                "edit_file",
                {"path": "repeated.txt", "old_text": "same", "new_text": "changed"},
            )
        self.assertEqual((self.workspace.root / "repeated.txt").read_text(), original)

        with self.assertRaisesRegex(ToolFailureError, "was not found"):
            self.tools.call(
                "edit_file",
                {"path": "repeated.txt", "old_text": "missing", "new_text": "changed"},
            )
        self.assertEqual((self.workspace.root / "repeated.txt").read_text(), original)

    def test_edit_all_is_explicit_and_binary_is_refused(self) -> None:
        self.workspace.write_text("repeated.txt", "x x x")
        result = self.tools.call(
            "edit_file",
            {
                "path": "repeated.txt",
                "old_text": "x",
                "new_text": "y",
                "replace_all": True,
            },
        )
        self.assertIn("3 replacements", result)
        self.assertEqual((self.workspace.root / "repeated.txt").read_text(), "y y y")

        (self.workspace.root / "binary").write_bytes(b"\xff\x00")
        with self.assertRaisesRegex(ToolFailureError, "not UTF-8 text"):
            self.tools.call(
                "edit_file",
                {"path": "binary", "old_text": "x", "new_text": "y"},
            )

    def test_tools_are_published_and_unknown_tool_list_includes_them(self) -> None:
        names = {definition.name for definition in self.tools.definitions()}
        self.assertTrue({"search_files", "edit_file"} <= names)
        with self.assertRaisesRegex(ToolFailureError, "edit_file"):
            self.tools.call("unknown", {})


if __name__ == "__main__":
    unittest.main()
